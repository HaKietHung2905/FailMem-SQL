import os
import re
import sqlite3
from typing import Optional, Dict, List

from src.models.google_genai import GoogleGenAI
from utils.sql_schema import load_schema
from utils.logging_utils import get_logger

logger = get_logger(__name__)

WIKISQL_ANNOTATION_RULES = """\
━━━ WIKISQL ANNOTATION RULES (follow exactly) ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
1. DEFAULT — bare SELECT, no aggregation:
   Most "What is X?" / "Which X?" / "Name the X" questions do NOT need
   MAX/MIN/SUM/COUNT — they just select the matching column.
   → SELECT col FROM wikisql_data WHERE ...
   Example: "What player played guard for Toronto in 1996-97?"
            → SELECT player FROM wikisql_data WHERE position = 'Guard'

2. MAXIMUM — ONLY when the question has an explicit superlative word
   ("highest", "most", "best", "latest", "top", "greatest", "maximum"):
   → SELECT MAX(col) FROM wikisql_data WHERE ...
   Example: "What is the highest pick number for Northwestern?"
            → SELECT MAX(pick) FROM wikisql_data WHERE college = 'Northwestern'
   Do NOT use MAX() just because the question starts with "What is the X" —
   only when a superlative word like above is present.

3. MINIMUM — ONLY when the question has an explicit superlative word
   ("lowest", "earliest", "first", "least", "smallest", "minimum"):
   → SELECT MIN(col) FROM wikisql_data WHERE ...

4. COUNTING RECORDS — use COUNT(col), NEVER COUNT(*):
   "How many [entities]?" → SELECT COUNT(col) FROM wikisql_data WHERE ...
   This also covers "total number of [entities]" / "number of [entities]" —
   despite containing the word "total", these ask you to COUNT matching
   rows, NOT sum a numeric column. "total number of X" is a COUNT trigger,
   not a SUM trigger — it takes priority over rule 5 below whenever the
   phrase "number of" is present.
   Example: "What is the total number of goals scored by Messi?"
            → SELECT COUNT(goals) FROM wikisql_data WHERE player = 'Messi'
            (NOT SUM(goals) — "number of X" means count the rows, even
            though "total" is also in the sentence)

5. TOTAL/SUM OVER MULTIPLE ROWS — use SUM() only when the question asks
   to add up a numeric quantity itself, with NO "number of" phrase present
   ("total goals", "combined attendance", "sum of points").
   Example: "What is the total attendance across all games?"
            → SELECT SUM(attendance) FROM wikisql_data
   Contrast with rule 4: "total NUMBER OF X" = COUNT; "total X" (X itself
   is the quantity being added) = SUM.

6. WHERE: include ALL filters stated, nothing more. No subqueries. No ORDER BY LIMIT 1.

7. COMPOUND WHERE VALUES — never split on commas:
   WHERE regular_season = '4th, Atlantic Division'  ← correct

8. String values: single quotes. Numeric values: no quotes.

9. STRIP QUOTE MARKS FROM THE QUESTION TEXT — if the question itself
   contains a value already wrapped in quote marks (straight or curly:
   " " or " "), do NOT copy those quote characters into the WHERE value.
   Only wrap the value in the single quotes SQL requires; drop any quote
   characters that were part of the question's own wording.
   Example: Q: '...first episode being "L.A."'
            WHERE first_episode = 'L.A.'   ← correct, quotes from the
            question text removed
            WHERE first_episode = '"L.A."' ← WRONG, embedded quote marks
            left in — this will not match the stored value

DECISION ORDER: check rules 2/3/4/5 for explicit trigger words first —
within that, check rule 4's "number of" phrase before rule 5's plain
"total"/"combined", since "number of" always wins when both appear.
If none apply, default to rule 1 (bare SELECT) — this is the MOST COMMON
case. Do not add MAX/MIN/SUM/COUNT unless a trigger word is present.
Always apply rule 9 regardless of which other rule fired.
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""

# ──────────────────────────────────────────────────────────────────────────
# NOTE: an earlier version of this file used a hard-coded per-db_id hint
# dict here. Removed — it doesn't scale to real deployments with many
# databases. Instead, _get_schema_string() below now surfaces sample column
# values directly from the database, so the model sees the actual data
# shape (e.g. that car_names.Make holds full trim strings, not just brand
# names) without needing a hand-written note per database.


def _is_server_error(exc: Exception) -> bool:
    _5xx = ("500","502","503","504","Internal Server Error","Bad Gateway",
            "Service Unavailable","Gateway Timeout")
    _403 = ("403","Forbidden","BILLING_DISABLED","billing to be enabled")
    # 401 (expired token) and 429 that survived the client's retries must NOT be
    # turned into 'SELECT 1': propagate so generate_predictions checkpoints + resumes.
    _auth_quota = ("401","Unauthorized","429","Too Many Requests","RESOURCE_EXHAUSTED")
    seen = set()
    node = exc
    while node is not None and id(node) not in seen:
        seen.add(id(node))
        if any(c in str(node) for c in _5xx): return True
        if any(c in repr(node) for c in _5xx): return True
        if any(c in str(node) for c in _403): return True
        if any(c in repr(node) for c in _403): return True
        if any(c in str(node) for c in _auth_quota): return True
        node = node.__cause__ or node.__context__
    return False



# ── Spider prompt header ─────────────────────────────────────────────────────
# SPIDER_HEADER_LEGACY_DEV is the header used for the submitted paper. Its
# worked examples (and several BAD/GOOD snippets) were taken from Spider DEV
# databases; 16 dev questions have a gold query that is EM-equivalent to a
# snippet in it (see scripts/check_prompt_leakage.py). SPIDER_HEADER_TRAIN
# keeps the same 22 rules but every example comes from Spider TRAIN databases
# that do not occur in dev. Select with SPIDER_PROMPT_EXAMPLES=train|legacy_dev
# (default: train).

SPIDER_HEADER_LEGACY_DEV = (
    "You are an expert SQL assistant. Generate a SQL query following Spider benchmark format.\n\n"
    "CRITICAL OUTPUT FORMAT:\n"
    "- Output ONLY the raw SQL query — no explanations, no reasoning, no comments\n"
    "- Do NOT include markdown fences, labels like 'SQL:', or footnotes\n"
    "- Start your response DIRECTLY with SELECT\n"
    "- ALWAYS output a complete query — SELECT ... FROM ... at minimum\n\n"
    "CRITICAL SPIDER FORMAT RULES:\n"
    "1. Use ONLY 'JOIN' — NEVER INNER/LEFT/RIGHT JOIN\n"
    "2. DO NOT use CASE statements\n"
    "3. Use lowercase for all identifiers, no trailing semicolons\n"
    "4. Single table queries: NEVER use table aliases\n"
    "5. TABLE ALIASES — STRICT: ONLY t1, t2, t3, t4 (ALWAYS with AS).\n"
    "   Spider parser ONLY resolves tN-style aliases — anything else causes parse errors.\n"
    "   GOOD: FROM pets AS t1 JOIN student AS t2 ON t1.petid = t2.stuid\n"
    "6. COLUMN QUALIFICATION: SELECT/GROUP BY/ORDER BY use bare column names "
    "(no tN.) — EXCEPT when the same column name exists in more than one "
    "joined table (e.g. both tables have 'id', 'name', or the JOIN key "
    "itself like 'document_id'). In that case you MUST qualify with tN. "
    "in SELECT/GROUP BY/ORDER BY too, or SQLite will reject the query with "
    "'ambiguous column name'.\n"
    "   BAD:  SELECT document_id FROM documents AS t1 JOIN paragraphs AS t2 "
    "ON t1.document_id = t2.document_id\n"
    "   GOOD: SELECT t1.document_id FROM documents AS t1 JOIN paragraphs AS t2 "
    "ON t1.document_id = t2.document_id\n"
    "   tN. prefixes ONLY in FROM/JOIN/ON/WHERE.\n"
    "7. MIN/MAX ROW: ORDER BY col ASC/DESC LIMIT 1 — NEVER WHERE col=(SELECT MIN...)\n"
    "8. OR vs UNION: WHERE col=v1 OR col=v2 — NEVER split into UNION\n"
    "9. COLUMN ORDER: exact order from the question\n"
    "10. STRING CASE: exact capitalisation from question in WHERE values\n"
    "11. HAVING vs WHERE: filter aggregates with HAVING after GROUP BY\n"
    "12. INTERSECT/UNION (see rule 16 for EXCEPT vs NOT IN specifically): "
    "INTERSECT='both/shared', UNION='either...or' — NEVER replace with self-JOIN\n"
    "13. DISTINCT only when question says 'unique'/'distinct' — NEVER COUNT(DISTINCT col)\n"
    "14. ALIAS-COLUMN CHECK: before writing tN.column, verify that column "
    "literally belongs to the table aliased as tN in THIS query's FROM/JOIN — "
    "never borrow a column name from a different joined table.\n"
    "15. GROUP BY ENTITY IDENTITY: when grouping to count/aggregate rows for an "
    "entity whose name you are ALSO selecting from a joined table, GROUP BY that "
    "table's id/primary-key column, NOT the display/name column — even though "
    "rule 6 prefers bare names elsewhere. This matters when the join key is the "
    "true grouping identity.\n"
    "   BAD:  SELECT t1.name, COUNT(*) FROM stadium AS t1 JOIN concert AS t2 "
    "ON t1.stadium_id = t2.stadium_id GROUP BY t1.name\n"
    "   GOOD: SELECT t1.name, COUNT(*) FROM stadium AS t1 JOIN concert AS t2 "
    "ON t1.stadium_id = t2.stadium_id GROUP BY t1.stadium_id\n"
    "16. EXCEPT vs NOT IN — choose based on WHAT is being excluded:\n"
    "   (a) Excluding whole rows of the SAME table/entity, where the two sides "
    "being compared use the SAME select columns (e.g. 'stadium names' vs "
    "'stadium names that had a 2014 concert') → use the literal set operator "
    "(EXCEPT/INTERSECT) — do NOT rewrite as NOT IN/subquery.\n"
    "       BAD:  SELECT name FROM stadium AS t1 WHERE t1.stadium_id NOT IN "
    "(SELECT t2.stadium_id FROM concert AS t2 WHERE t2.year = 2014)\n"
    "       GOOD: SELECT name FROM stadium EXCEPT SELECT t2.name FROM concert AS t1 "
    "JOIN stadium AS t2 ON t1.stadium_id = t2.stadium_id WHERE t1.year = 2014\n"
    "   (b) Excluding entities based on membership in a DIFFERENT joined "
    "relationship — e.g. 'students who have a dog but do NOT have a cat' (the "
    "exclusion condition comes through a join table, not a direct column on the "
    "same row) → use a CORRELATED NOT IN subquery on the entity's id/primary "
    "key. Do NOT use EXCEPT here — EXCEPT compares the SELECTed columns "
    "directly, which silently produces wrong results whenever those columns "
    "don't uniquely identify entity membership (e.g. an aggregate like avg(), "
    "or a column that repeats across different entities).\n"
    "       BAD:  SELECT avg(age) FROM student EXCEPT SELECT t2.age FROM has_pet "
    "AS t1 JOIN student AS t2 ON t1.stuid = t2.stuid\n"
    "       GOOD: SELECT avg(age) FROM student WHERE stuid NOT IN "
    "(SELECT stuid FROM has_pet)\n"
    "       GOOD: SELECT t1.fname, t1.age FROM student AS t1 JOIN has_pet AS t2 "
    "ON t1.stuid = t2.stuid JOIN pets AS t3 ON t3.petid = t2.petid "
    "WHERE t3.pettype = 'dog' AND t1.stuid NOT IN (SELECT t1.stuid FROM student "
    "AS t1 JOIN has_pet AS t2 ON t1.stuid = t2.stuid JOIN pets AS t3 "
    "ON t3.petid = t2.petid WHERE t3.pettype = 'cat')\n"
    "   Rule of thumb: if the SELECT list alone would not uniquely determine "
    "which row to exclude, use NOT IN on the id column, not EXCEPT.\n"
    "17. FILTER-BY-EXTREME-VALUE SUBQUERY: when a WHERE clause needs to match "
    "rows against 'the row with the highest/lowest X' (as a FILTER, not the "
    "top-level answer), prefer a correlated subquery using ORDER BY ... LIMIT 1 "
    "on the id column — same spirit as rule 7. Do NOT rewrite it as "
    "WHERE X = (SELECT MAX(X)/MIN(X) ...).\n"
    "   BAD:  SELECT COUNT(*) FROM concert AS t1 JOIN stadium AS t2 "
    "ON t1.stadium_id = t2.stadium_id WHERE t2.capacity = (SELECT MAX(capacity) FROM stadium)\n"
    "   GOOD: SELECT COUNT(*) FROM concert WHERE stadium_id = "
    "(SELECT stadium_id FROM stadium ORDER BY capacity DESC LIMIT 1)\n"
    "18. SUPERLATIVE DIRECTION — map the question's word to ORDER BY direction "
    "explicitly, don't guess:\n"
    "   DESC (biggest/most first): highest, most, greatest, largest, maximum, "
    "latest, top\n"
    "   ASC (smallest/least first): lowest, least, smallest, minimum, earliest, "
    "shortest, youngest (smallest age)\n"
    "   'the car with the GREATEST accelerate' → ORDER BY accelerate DESC LIMIT 1 "
    "(NOT ASC).\n"
    "19. EXACT SCHEMA COLUMN MATCH: before mapping a question phrase to a "
    "column, scan the FULL column list given in the schema below. If the "
    "schema already contains a column whose name directly matches the concept "
    "asked (e.g. a column literally named 'average', 'song_name', 'model'), "
    "use that EXACT column — do NOT substitute a similarly-named-but-different "
    "column (e.g. using 'name' when the question means 'song_name'), and do "
    "NOT recompute a value with a SQL function (e.g. AVG(capacity)) when the "
    "schema already has a precomputed column with a matching name (e.g. a "
    "column literally called 'average').\n"
    "20. SELECT ONLY WHAT'S ASKED: do not add extra supporting columns (e.g. "
    "COUNT(*), an aggregate, an id column) that the question did not request, "
    "even if they seem helpful for context.\n"
    "   Q: 'Which year had the most concerts?' → SELECT ONLY the year, do NOT "
    "also SELECT COUNT(*).\n"
    "21. JOIN ONLY VIA LISTED FOREIGN KEYS: only join two tables directly if "
    "their connection is explicitly listed under 'Foreign Keys:' in the schema "
    "below. If the tables you need are NOT listed as directly connected, they "
    "are related through an INTERMEDIATE table — find the table that has a "
    "listed foreign key to BOTH, and join through it (A→B→C), rather than "
    "guessing a direct join between A and C using columns that merely have "
    "similar names (e.g. both tables having an 'id' column does not mean they "
    "are directly related).\n"
    "22. TRUST THE SAMPLE VALUES: where the schema below shows example values "
    "for a column, use them to judge what that column actually contains — a "
    "column's NAME can be misleading (e.g. a column called 'Make' whose sample "
    "values look like full model names, not just brand names). When a "
    "question's value looks like it could belong to more than one column, "
    "match it against the column whose SAMPLE VALUES actually contain that "
    "kind of value, not the column whose name sounds closest in English.\n"
    "\nEXAMPLES:\n"
    "Q: Which model has the smallest horsepower?\n"
    "A: SELECT t1.model FROM car_names AS t1 JOIN cars_data AS t2 ON t1.makeid = t2.id "
    "ORDER BY t2.horsepower ASC LIMIT 1\n\n"
    "Q: Find average and max age for each pet type.\n"
    "A: SELECT avg(pet_age), max(pet_age), pettype FROM pets GROUP BY pettype\n\n"
    "Q: How many pets are owned by students older than 20?\n"
    "A: SELECT COUNT(*) FROM has_pet AS t1 JOIN student AS t2 ON t1.stuid = t2.stuid "
    "WHERE t2.age > 20\n\n"
    "Q: Show the stadium name and number of concerts for each stadium.\n"
    "A: SELECT t1.name, COUNT(*) FROM stadium AS t1 JOIN concert AS t2 "
    "ON t1.stadium_id = t2.stadium_id GROUP BY t1.stadium_id\n\n"
    "Q: Show names of stadiums without a concert in 2014.\n"
    "A: SELECT name FROM stadium EXCEPT SELECT t2.name FROM concert AS t1 "
    "JOIN stadium AS t2 ON t1.stadium_id = t2.stadium_id WHERE t1.year = 2014\n\n"
    "Q: How many concerts happened in the stadium with the highest capacity?\n"
    "A: SELECT COUNT(*) FROM concert WHERE stadium_id = "
    "(SELECT stadium_id FROM stadium ORDER BY capacity DESC LIMIT 1)\n\n"
    "Q: Find the first name and age of students who have a dog but do not have "
    "a cat as a pet.\n"
    "A: SELECT t1.fname, t1.age FROM student AS t1 JOIN has_pet AS t2 "
    "ON t1.stuid = t2.stuid JOIN pets AS t3 ON t3.petid = t2.petid "
    "WHERE t3.pettype = 'dog' AND t1.stuid NOT IN (SELECT t1.stuid FROM student "
    "AS t1 JOIN has_pet AS t2 ON t1.stuid = t2.stuid JOIN pets AS t3 "
    "ON t3.petid = t2.petid WHERE t3.pettype = 'cat')\n\n"
)

# Same 22 rules as SPIDER_HEADER_LEGACY_DEV. Every example/snippet is either a
# Spider TRAIN gold query or a query hand-written on a TRAIN-only database
# (race_track, body_builder, loan_1, dorm_1, bike_1, county_public_safety,
# twitter_1, department_management). None of these databases occurs in dev.
SPIDER_HEADER_TRAIN = (
    "You are an expert SQL assistant. Generate a SQL query following Spider benchmark format.\n\n"
    "CRITICAL OUTPUT FORMAT:\n"
    "- Output ONLY the raw SQL query — no explanations, no reasoning, no comments\n"
    "- Do NOT include markdown fences, labels like 'SQL:', or footnotes\n"
    "- Start your response DIRECTLY with SELECT\n"
    "- ALWAYS output a complete query — SELECT ... FROM ... at minimum\n\n"
    "CRITICAL SPIDER FORMAT RULES:\n"
    "1. Use ONLY 'JOIN' — NEVER INNER/LEFT/RIGHT JOIN\n"
    "2. DO NOT use CASE statements\n"
    "3. Use lowercase for all identifiers, no trailing semicolons\n"
    "4. Single table queries: NEVER use table aliases\n"
    "5. TABLE ALIASES — STRICT: ONLY t1, t2, t3, t4 (ALWAYS with AS).\n"
    "   Spider parser ONLY resolves tN-style aliases — anything else causes parse errors.\n"
    "   GOOD: FROM trip AS t1 JOIN station AS t2 ON t1.start_station_id = t2.id\n"
    "6. COLUMN QUALIFICATION: SELECT/GROUP BY/ORDER BY use bare column names "
    "(no tN.) — EXCEPT when the same column name exists in more than one "
    "joined table (e.g. both tables have 'id', 'name', or the JOIN key "
    "itself like 'uid'). In that case you MUST qualify with tN. "
    "in SELECT/GROUP BY/ORDER BY too, or SQLite will reject the query with "
    "'ambiguous column name'.\n"
    "   BAD:  SELECT uid FROM user_profiles AS t1 JOIN tweets AS t2 "
    "ON t1.uid = t2.uid\n"
    "   GOOD: SELECT t1.uid FROM user_profiles AS t1 JOIN tweets AS t2 "
    "ON t1.uid = t2.uid\n"
    "   tN. prefixes ONLY in FROM/JOIN/ON/WHERE.\n"
    "7. MIN/MAX ROW: ORDER BY col ASC/DESC LIMIT 1 — NEVER WHERE col=(SELECT MIN...)\n"
    "8. OR vs UNION: WHERE col=v1 OR col=v2 — NEVER split into UNION\n"
    "9. COLUMN ORDER: exact order from the question\n"
    "10. STRING CASE: exact capitalisation from question in WHERE values\n"
    "11. HAVING vs WHERE: filter aggregates with HAVING after GROUP BY\n"
    "12. INTERSECT/UNION (see rule 16 for EXCEPT vs NOT IN specifically): "
    "INTERSECT='both/shared', UNION='either...or' — NEVER replace with self-JOIN\n"
    "13. DISTINCT only when question says 'unique'/'distinct' — NEVER COUNT(DISTINCT col)\n"
    "14. ALIAS-COLUMN CHECK: before writing tN.column, verify that column "
    "literally belongs to the table aliased as tN in THIS query's FROM/JOIN — "
    "never borrow a column name from a different joined table.\n"
    "15. GROUP BY ENTITY IDENTITY: when grouping to count/aggregate rows for an "
    "entity whose name you are ALSO selecting from a joined table, GROUP BY that "
    "table's id/primary-key column, NOT the display/name column — even though "
    "rule 6 prefers bare names elsewhere. This matters when the join key is the "
    "true grouping identity.\n"
    "   BAD:  SELECT t2.name, COUNT(*) FROM race AS t1 JOIN track AS t2 "
    "ON t1.track_id = t2.track_id GROUP BY t2.name\n"
    "   GOOD: SELECT t2.name, COUNT(*) FROM race AS t1 JOIN track AS t2 "
    "ON t1.track_id = t2.track_id GROUP BY t1.track_id\n"
    "16. EXCEPT vs NOT IN — choose based on WHAT is being excluded:\n"
    "   (a) Excluding whole rows of the SAME table/entity, where the two sides "
    "being compared use the SAME select columns (e.g. 'track names' vs "
    "'track names that had a GT race') → use the literal set operator "
    "(EXCEPT/INTERSECT) — do NOT rewrite as NOT IN/subquery.\n"
    "       BAD:  SELECT name FROM track AS t1 WHERE t1.track_id NOT IN "
    "(SELECT t2.track_id FROM race AS t2 WHERE t2.class = 'GT')\n"
    "       GOOD: SELECT name FROM track EXCEPT SELECT t2.name FROM race AS t1 "
    "JOIN track AS t2 ON t1.track_id = t2.track_id WHERE t1.class = 'GT'\n"
    "   (b) Excluding entities based on membership in a DIFFERENT joined "
    "relationship — e.g. 'dorms that have a TV Lounge but do NOT have a Study "
    "Room' (the exclusion condition comes through a join table, not a direct "
    "column on the same row) → use a CORRELATED NOT IN subquery on the entity's "
    "id/primary key. Do NOT use EXCEPT here — EXCEPT compares the SELECTed "
    "columns directly, which silently produces wrong results whenever those "
    "columns don't uniquely identify entity membership (e.g. an aggregate like "
    "avg(), or a column that repeats across different entities).\n"
    "       BAD:  SELECT avg(credit_score) FROM customer EXCEPT SELECT t2.credit_score "
    "FROM loan AS t1 JOIN customer AS t2 ON t1.cust_id = t2.cust_id\n"
    "       GOOD: SELECT avg(credit_score) FROM customer WHERE cust_id NOT IN "
    "(SELECT cust_id FROM loan)\n"
    "       GOOD: SELECT t1.dorm_name FROM dorm AS t1 JOIN has_amenity AS t2 "
    "ON t1.dormid = t2.dormid JOIN dorm_amenity AS t3 ON t2.amenid = t3.amenid "
    "WHERE t3.amenity_name = 'TV Lounge' AND t1.dormid NOT IN (SELECT t1.dormid "
    "FROM dorm AS t1 JOIN has_amenity AS t2 ON t1.dormid = t2.dormid JOIN "
    "dorm_amenity AS t3 ON t2.amenid = t3.amenid WHERE t3.amenity_name = 'Study Room')\n"
    "   Rule of thumb: if the SELECT list alone would not uniquely determine "
    "which row to exclude, use NOT IN on the id column, not EXCEPT.\n"
    "17. FILTER-BY-EXTREME-VALUE SUBQUERY: when a WHERE clause needs to match "
    "rows against 'the row with the highest/lowest X' (as a FILTER, not the "
    "top-level answer), prefer a correlated subquery using ORDER BY ... LIMIT 1 "
    "on the id column — same spirit as rule 7. Do NOT rewrite it as "
    "WHERE X = (SELECT MAX(X)/MIN(X) ...).\n"
    "   BAD:  SELECT COUNT(*) FROM city AS t1 JOIN county_public_safety AS t2 "
    "ON t1.county_id = t2.county_id WHERE t2.police_officers = "
    "(SELECT MAX(police_officers) FROM county_public_safety)\n"
    "   GOOD: SELECT COUNT(*) FROM city WHERE county_id = "
    "(SELECT county_id FROM county_public_safety ORDER BY police_officers DESC LIMIT 1)\n"
    "18. SUPERLATIVE DIRECTION — map the question's word to ORDER BY direction "
    "explicitly, don't guess:\n"
    "   DESC (biggest/most first): highest, most, greatest, largest, maximum, "
    "latest, top\n"
    "   ASC (smallest/least first): lowest, least, smallest, minimum, earliest, "
    "shortest, youngest (smallest age)\n"
    "   'the body builder with the GREATEST body weight' → ORDER BY weight DESC "
    "LIMIT 1 (NOT ASC).\n"
    "19. EXACT SCHEMA COLUMN MATCH: before mapping a question phrase to a "
    "column, scan the FULL column list given in the schema below. If the "
    "schema already contains a column whose name directly matches the concept "
    "asked (e.g. a column literally named 'total', 'track_name', 'model'), "
    "use that EXACT column — do NOT substitute a similarly-named-but-different "
    "column (e.g. using 'name' when the question means 'track_name'), and do "
    "NOT recompute a value with a SQL function (e.g. SUM(points)) when the "
    "schema already has a precomputed column with a matching name (e.g. a "
    "column literally called 'total').\n"
    "20. SELECT ONLY WHAT'S ASKED: do not add extra supporting columns (e.g. "
    "COUNT(*), an aggregate, an id column) that the question did not request, "
    "even if they seem helpful for context.\n"
    "   Q: 'In which year were most departments established?' → SELECT ONLY the "
    "year, do NOT also SELECT COUNT(*).\n"
    "21. JOIN ONLY VIA LISTED FOREIGN KEYS: only join two tables directly if "
    "their connection is explicitly listed under 'Foreign Keys:' in the schema "
    "below. If the tables you need are NOT listed as directly connected, they "
    "are related through an INTERMEDIATE table — find the table that has a "
    "listed foreign key to BOTH, and join through it (A→B→C), rather than "
    "guessing a direct join between A and C using columns that merely have "
    "similar names (e.g. both tables having an 'id' column does not mean they "
    "are directly related).\n"
    "22. TRUST THE SAMPLE VALUES: where the schema below shows example values "
    "for a column, use them to judge what that column actually contains — a "
    "column's NAME can be misleading (e.g. a column called 'type' whose sample "
    "values look like brand names, not categories). When a question's value "
    "looks like it could belong to more than one column, match it against the "
    "column whose SAMPLE VALUES actually contain that kind of value, not the "
    "column whose name sounds closest in English.\n"
    "\nEXAMPLES:\n"
    "Q: What is the name of the body builder with the greatest body weight?\n"
    "A: SELECT t2.name FROM body_builder AS t1 JOIN people AS t2 ON t1.people_id = t2.people_id "
    "ORDER BY t2.weight DESC LIMIT 1\n\n"
    "Q: Find the average and oldest age for students with different sex.\n"
    "A: SELECT avg(age), max(age), sex FROM student GROUP BY sex\n\n"
    "Q: How many trips started from a station with more than 20 docks?\n"
    "A: SELECT COUNT(*) FROM trip AS t1 JOIN station AS t2 ON t1.start_station_id = t2.id "
    "WHERE t2.dock_count > 20\n\n"
    "Q: Show the name of track and the number of races in each track.\n"
    "A: SELECT t2.name, COUNT(*) FROM race AS t1 JOIN track AS t2 "
    "ON t1.track_id = t2.track_id GROUP BY t1.track_id\n\n"
    "Q: What are the names for tracks without a race in class 'GT'?\n"
    "A: SELECT name FROM track EXCEPT SELECT t2.name FROM race AS t1 "
    "JOIN track AS t2 ON t1.track_id = t2.track_id WHERE t1.class = 'GT'\n\n"
    "Q: How many cities are in the county with the most police officers?\n"
    "A: SELECT COUNT(*) FROM city WHERE county_id = "
    "(SELECT county_id FROM county_public_safety ORDER BY police_officers DESC LIMIT 1)\n\n"
    "Q: Find the name of dorms which have a TV Lounge but no Study Room as amenity.\n"
    "A: SELECT t1.dorm_name FROM dorm AS t1 JOIN has_amenity AS t2 "
    "ON t1.dormid = t2.dormid JOIN dorm_amenity AS t3 ON t2.amenid = t3.amenid "
    "WHERE t3.amenity_name = 'TV Lounge' AND t1.dormid NOT IN (SELECT t1.dormid "
    "FROM dorm AS t1 JOIN has_amenity AS t2 ON t1.dormid = t2.dormid JOIN "
    "dorm_amenity AS t3 ON t2.amenid = t3.amenid WHERE t3.amenity_name = 'Study Room')\n\n"
)

SPIDER_PROMPT_VARIANTS = {
    "train": SPIDER_HEADER_TRAIN,
    "legacy_dev": SPIDER_HEADER_LEGACY_DEV,
}


def spider_prompt_variant() -> str:
    v = os.getenv("SPIDER_PROMPT_EXAMPLES", "train").strip().lower()
    if v not in SPIDER_PROMPT_VARIANTS:
        raise ValueError(f"SPIDER_PROMPT_EXAMPLES must be one of {sorted(SPIDER_PROMPT_VARIANTS)}, got {v!r}")
    return v


def spider_prompt_header() -> str:
    return SPIDER_PROMPT_VARIANTS[spider_prompt_variant()]


class SQLGenerator:
    """Generates SQL queries from natural language questions using Google GenAI"""

    def __init__(
        self,
        model_name: str = (
            os.getenv("MODEL_NAME")
            or os.getenv("GEMINI_MODEL")
            or "meta/llama-4-maverick-17b-128e-instruct-maas"
        ),
        api_key: Optional[str] = None,
    ):
        self.model_name = model_name
        self.api_key    = api_key
        use_vertex = os.getenv("USE_VERTEX_AI", "").lower() == "true"
        self.model = GoogleGenAI(
            model_name=model_name,
            api_key=api_key,
            use_vertex_ai=use_vertex,
            location=os.getenv("VERTEX_AI_LOCATION", "us-central1"),
        )

    # ──────────────────────────────────────────────────────────────────────────
    # WikiSQL detection
    # ──────────────────────────────────────────────────────────────────────────

    @staticmethod
    def _is_wikisql(db_path: str) -> bool:
        if "wikisql" in db_path.lower():
            return True
        try:
            conn = sqlite3.connect(db_path)
            cur  = conn.cursor()
            cur.execute("SELECT name FROM sqlite_master WHERE type='table'")
            tables = [r[0] for r in cur.fetchall()]
            conn.close()
            return "wikisql_data" in tables
        except Exception:
            return False

    # ──────────────────────────────────────────────────────────────────────────
    # Prompt-injection helpers (Semantic Layer + Semantic RAG)
    # ──────────────────────────────────────────────────────────────────────────

    def _format_semantic_hints_block(self, semantic_hints: Optional[str]) -> str:
        """Pass through pre-formatted Semantic Layer hints (see SemanticPipeline)."""
        if not semantic_hints:
            return ""
        return semantic_hints + "\n"

    def _format_few_shot_block(self, few_shot_examples: Optional[List[Dict]]) -> str:
        """Format retrieved few-shot examples (Ek(q)) as a prompt block."""
        if not few_shot_examples:
            return ""
        lines = ["RETRIEVED SIMILAR EXAMPLES (from training set):"]
        for i, ex in enumerate(few_shot_examples, 1):
            q = ex.get('question', ex.get('original_question', ''))
            sql = ex.get('sql_query', ex.get('sql', ''))
            if q and sql:
                lines.append(f"Example {i}:")
                lines.append(f"Q: {q}")
                lines.append(f"SQL: {sql}")
        if len(lines) == 1:
            return ""
        lines.append(
            "\nNote: the examples above are for SQL STRUCTURE only. "
            "For WHERE string values, always copy the EXACT capitalisation "
            "from the CURRENT question below, ignoring how examples wrote theirs."
        )
        lines.append("")
        return "\n".join(lines) + "\n"

    def _ground_literal_casing(self, sql: str, db_path: str) -> str:

        literal_re = re.compile(r"=\s*'([^']*)'")
        matches = list(literal_re.finditer(sql))
        if not matches:
            return sql

        try:
            conn = sqlite3.connect(db_path)
            cur = conn.cursor()
            cur.execute("SELECT name FROM sqlite_master WHERE type='table'")
            tables = [r[0] for r in cur.fetchall()]

            text_columns = []
            for t in tables:
                cur.execute(f"PRAGMA table_info('{t}')")
                for col in cur.fetchall():
                    col_name, col_type = col[1], (col[2] or "").upper()
                    if "CHAR" in col_type or "TEXT" in col_type or "CLOB" in col_type:
                        text_columns.append((t, col_name))

            corrected = sql
            for m in matches:
                value = m.group(1)

                found_values = set()
                for table, col in text_columns:
                    try:
                        cur.execute(
                            f"SELECT DISTINCT trim(\"{col}\") FROM \"{table}\" "
                            f"WHERE trim(lower(\"{col}\")) = trim(lower(?)) LIMIT 2",
                            (value,)
                        )
                        for row in cur.fetchall():
                            if row[0] is not None:
                                found_values.add(str(row[0]))
                    except Exception:
                        continue
                    if len(found_values) > 1:
                        break

                if len(found_values) == 1:
                    canonical = found_values.pop().strip()
                    if canonical and canonical != value:
                        corrected = corrected.replace(f"'{value}'", f"'{canonical}'", 1)

            conn.close()
            return corrected
        except Exception as e:
            logger.debug(f"Value grounding skipped: {e}")
            return sql
    def _normalize_count_star(self, sql: str) -> str:
        def repl(m):
            inner = m.group(1).strip()
            if inner.upper().startswith('DISTINCT'):
                return m.group(0)
            return 'COUNT(*)'
        return re.sub(r'COUNT\s*\(\s*([^)]+?)\s*\)', repl, sql, flags=re.IGNORECASE)

    def _qualify_ambiguous_select_columns(self, sql: str, db_path: str) -> str:
    
        m_select = re.search(r'^SELECT\s+(?:DISTINCT\s+)?(.*?)\s+FROM\s', sql, re.IGNORECASE)
        if not m_select:
            return sql
        select_clause = m_select.group(1)

        alias_order = re.findall(r'(\w+)\s+AS\s+(t\d+)', sql, re.IGNORECASE)
        if len(alias_order) < 2:
            return sql

        try:
            conn = sqlite3.connect(db_path)
            cur = conn.cursor()
            alias_cols = {}
            for table, alias in alias_order:
                cur.execute(f"PRAGMA table_info(\"{table}\")")
                alias_cols[alias] = {r[1].lower() for r in cur.fetchall()}
            conn.close()
        except Exception:
            return sql

        parts = [p.strip() for p in select_clause.split(',')]
        new_parts = []
        changed = False
        for part in parts:
            m = re.match(r'^(\w+)$', part)  # cột trần, không hàm, không đã qualify
            if not m:
                new_parts.append(part)
                continue
            col = m.group(1)
            if col.lower() == '*':
                new_parts.append(part)
                continue
            owners = [a for a, cols in alias_cols.items() if col.lower() in cols]
            if len(owners) >= 2:
                new_parts.append(f"{owners[0]}.{col}")
                changed = True
            else:
                new_parts.append(part)

        if not changed:
            return sql

        new_select = ', '.join(new_parts)
        return sql[:m_select.start(1)] + new_select + sql[m_select.end(1):]

    # ──────────────────────────────────────────────────────────────────────────
    # Public API
    # ──────────────────────────────────────────────────────────────────────────
    def _validate_alias_columns(self, sql: str, db_path: str) -> Optional[str]:
        alias_map = {}
        for m in re.finditer(r'(\w+)\s+AS\s+(t\d+)', sql, re.IGNORECASE):
            alias_map[m.group(2).lower()] = m.group(1)

        if not alias_map:
            return None

        try:
            conn = sqlite3.connect(db_path)
            cur = conn.cursor()
            table_cols = {}
            for table in set(alias_map.values()):
                cur.execute(f"PRAGMA table_info(\"{table}\")")
                table_cols[table] = {r[1].lower() for r in cur.fetchall()}
            conn.close()
        except Exception:
            return None

        for m in re.finditer(r'\b(t\d+)\.(\w+)\b', sql, re.IGNORECASE):
            alias, col = m.group(1).lower(), m.group(2).lower()
            table = alias_map.get(alias)
            if table and col not in table_cols.get(table, set()):
                return (f"Column '{col}' does not exist in table '{table}' "
                        f"(aliased as {alias}). Check which table actually has this column.")
        return None
    def generate(
        self,
        question: str,
        db_path: str,
        schema_info: Optional[Dict] = None,
        few_shot_examples: Optional[List[Dict]] = None,
        semantic_hints: Optional[str] = None,
        strategy_hints: Optional[str] = None,
        temperature: float = 0.0,
    ) -> str:
        """
        Generate SQL.

        Attempt 1: full prompt (Semantic Layer hints + Semantic RAG few-shot),
                   prefill="SELECT "
        Attempt 2: terse prompt,  prefill="SELECT * FROM "  ← forces FROM clause
        Attempt 3: minimal schema, prefill="SELECT * FROM "
        Fallback:  SELECT 1
        """
        if not os.path.exists(db_path):
            logger.error(f"Database not found at {db_path}")
            return "SELECT 1"

        schema_str = (
            self._format_schema_dict(schema_info)
            if schema_info else self._get_schema_string(db_path)
        )
        is_wikisql = self._is_wikisql(db_path)

        # Attempt 1: full prompt (Semantic Layer hints + Semantic RAG few-shot)
        prompt = self._construct_prompt(
            question, schema_str, is_wikisql=is_wikisql,
            few_shot_examples=few_shot_examples,
            semantic_hints=semantic_hints,
            strategy_hints=strategy_hints,
        )
        try:
            sql = self._clean_sql(self.model.generate(prompt, prefill="SELECT ", temperature=temperature))
        except Exception as e:
            if _is_server_error(e): raise
            logger.error(f"Generation attempt 1 failed: {e}")
            sql = ""

        # Attempt 2: terse prompt + FROM prefill
        if not sql:
            prompt2 = self._build_terse_prompt(question, schema_str)
            try:
                sql = self._clean_sql(
                    self.model.generate(prompt2, prefill="SELECT * FROM "))
                if sql:
                    logger.info(f"Terse+FROM prefill recovered SQL for: {question!r}")
            except Exception as e:
                if _is_server_error(e): raise
                logger.error(f"Generation attempt 2 (terse+FROM) failed: {e}")
                sql = ""

        # Attempt 3: minimal schema + FROM prefill
        if not sql:
            minimal = self._get_minimal_schema_string(db_path)
            prompt3 = (
                "Write ONE complete SQL SELECT query. Output ONLY SQL.\n"
                "MUST include FROM clause with correct table(s).\n"
                "Use ONLY t1, t2, t3 as aliases (never p, s, hp or other names).\n\n"
                f"Schema:\n{minimal}\n\n"
                f"Question: {question}\n\nSQL:"
            )
            try:
                sql = self._clean_sql(
                    self.model.generate(prompt3, prefill="SELECT * FROM "))
                if sql:
                    logger.info(f"Minimal+FROM prefill recovered SQL for: {question!r}")
            except Exception as e:
                if _is_server_error(e): raise
                logger.error(f"Generation attempt 3 (minimal+FROM) failed: {e}")
                sql = ""

        if not sql:
            logger.error(f"All generation attempts failed for: {question!r} → SELECT 1")
            return "SELECT 1"

        sql = self._normalize_for_spider(sql)
        sql = self._qualify_ambiguous_select_columns(sql, db_path)
        sql = self._normalize_count_star(sql)
        sql = self._ground_literal_casing(sql, db_path)
        alias_error = self._validate_alias_columns(sql, db_path)
        if alias_error:
            logger.warning(f"Alias-column mismatch detected: {alias_error}")
            fix_prompt = (
                "The following SQL has a column error. Fix ONLY the wrong column "
                "reference, keep everything else identical.\n\n"
                f"Schema:\n{schema_str}\n\n"
                f"Question: {question}\n\n"
                f"SQL with error: {sql}\n"
                f"Error: {alias_error}\n\n"
                "Corrected SQL:"
            )
            try:
                fixed = self._clean_sql(self.model.generate(fix_prompt, prefill="SELECT "))
                if fixed and not self._validate_alias_columns(fixed, db_path):
                    sql = self._ground_literal_casing(self._normalize_for_spider(fixed), db_path)
            except Exception as e:
                logger.debug(f"Self-correction retry failed: {e}")
        return sql

    def _format_strategy_block(self, strategy_hints: Optional[str]) -> str:
        """Format ReasoningBank strategies as their OWN prompt block —
        never mixed into the 'Question:' field."""
        if not strategy_hints:
            return ""
        return (
            "REASONING STRATEGIES (learned from prior similar queries — "
            "apply only if relevant, do not force):\n"
            + strategy_hints + "\n"
        )
    
    # ──────────────────────────────────────────────────────────────────────────
    # Prompt builders
    # ──────────────────────────────────────────────────────────────────────────

    def _construct_prompt(
        self,
        question: str,
        schema_str: str,
        is_wikisql: bool = False,
        few_shot_examples: Optional[List[Dict]] = None,
        semantic_hints: Optional[str] = None,
        strategy_hints: Optional[str] = None,
        max_prompt_tokens: int = 6000,
    ) -> str:
        if is_wikisql:
            return self._construct_prompt_wikisql(
                question, schema_str, few_shot_examples, semantic_hints, strategy_hints)
        return self._construct_prompt_spider(
            question, schema_str, few_shot_examples, semantic_hints, strategy_hints,
            max_prompt_tokens=max_prompt_tokens)
    
    def _estimate_tokens(self, text: str) -> int:
        """Rough estimate: ~4 chars/token for English + SQL-mixed text."""
        return len(text) // 4 if text else 0

    def _construct_prompt_spider(
        self,
        question: str,
        schema_str: str,
        few_shot_examples: Optional[List[Dict]] = None,
        semantic_hints: Optional[str] = None,
        strategy_hints: Optional[str] = None,
        max_prompt_tokens: int = 6000,
    ) -> str:
        # ── Phần BẮT BUỘC, không bao giờ bị cắt: rules + schema + question ──
        header = spider_prompt_header()
        schema_block = f"Database Schema:\n{schema_str}\n\n"
        tail = f"Question: {question}\n\nSQL:"

        fixed_cost = self._estimate_tokens(header + schema_block + tail)
        budget_left = max_prompt_tokens - fixed_cost

       
        semantic_block = self._format_semantic_hints_block(semantic_hints)
        few_shot_block = self._format_few_shot_block(few_shot_examples)
        strategy_block = self._format_strategy_block(strategy_hints)

        optional_ordered = [
            ("semantic_hints", semantic_block),
            ("few_shot_examples", few_shot_block),
            ("strategy_hints", strategy_block),
        ]

        included = []
        for name, block in optional_ordered:
            if not block:
                continue
            cost = self._estimate_tokens(block)
            if cost <= budget_left:
                included.append(block)
                budget_left -= cost
            else:
                logger.debug(
                    f"Prompt budget exceeded ({max_prompt_tokens} tok cap) — "
                    f"dropping '{name}' block (~{cost} tok, only {budget_left} left)"
                )

        return header + schema_block + "".join(included) + tail
    
    def _construct_prompt_wikisql(
        self,
        question: str,
        schema_str: str,
        few_shot_examples: Optional[List[Dict]] = None,
        semantic_hints: Optional[str] = None,
        strategy_hints: Optional[str] = None,
    ) -> str:
        return (
            "You are a Text-to-SQL expert for WikiSQL.\n\n"
            "OUTPUT RULES:\n"
            "- Output ONE SQL SELECT query only. No explanations. No markdown. No semicolon.\n"
            "- Table name is always: wikisql_data\n"
            "- Use EXACTLY the column names from the schema (case-preserved).\n"
            "- NEVER use subqueries or nested SELECT.\n\n"
            f"{WIKISQL_ANNOTATION_RULES}\n"
            f"Database Schema:\n{schema_str}\n\n"
            "EXAMPLES:\n"
            "Q: What is the highest pick number for Northwestern?\n"
            "A: SELECT MAX(pick) FROM wikisql_data WHERE college = 'Northwestern'\n\n"
            "Q: What is the pick number for Northwestern?\n"
            "A: SELECT pick FROM wikisql_data WHERE college = 'Northwestern'\n\n"
            "Q: How many players on Toronto in 2005-06?\n"
            "A: SELECT COUNT(player) FROM wikisql_data WHERE years_in_toronto = '2005-06'\n\n"
            "Q: What player played guard for Toronto in 1996-97?\n"
            "A: SELECT player FROM wikisql_data WHERE position = 'Guard'\n\n"
            "Q: What is the total number of goals scored by Messi?\n"
            "A: SELECT COUNT(goals) FROM wikisql_data WHERE player = 'Messi'\n"
            "   (COUNT, not SUM — \"number of X\" means count rows)\n\n"
            "Q: What is the total attendance across all games in 2010?\n"
            "A: SELECT SUM(attendance) FROM wikisql_data WHERE year = '2010'\n"
            "   (SUM — no \"number of\" phrase, attendance itself is being added)\n\n"
            "Q: Who directed the episode with first episode being \"L.A.\"?\n"
            "A: SELECT director FROM wikisql_data WHERE first_episode = 'L.A.'\n"
            "   (quote marks from the question text stripped, not copied in)\n\n"
            f"{self._format_semantic_hints_block(semantic_hints)}"
            f"{self._format_few_shot_block(few_shot_examples)}"
            f"{self._format_strategy_block(strategy_hints)}"
            f"Question: {question}\n"
            "SQL:"
        )

    def _build_terse_prompt(self, question: str, schema_str: str) -> str:
        return (
            "Write ONE complete SQL SELECT query. Output ONLY SQL.\n"
            "MUST include FROM clause. Use ONLY t1, t2, t3 as aliases (never p, s, hp etc).\n\n"
            f"Schema:\n{schema_str}\n\n"
            f"Question: {question}\n\nSQL:"
        )

    # ──────────────────────────────────────────────────────────────────────────
    # SQL extraction
    # ──────────────────────────────────────────────────────────────────────────

    def _clean_sql(self, result: str) -> str:
        if not result or not result.strip():
            return ""
        text = result.strip()

        m = re.search(r"```sql\s*(.*?)\s*```", text, re.IGNORECASE | re.DOTALL)
        if m: return self._finalize(m.group(1))

        m = re.search(r"```\s*(SELECT\b.*?)\s*```", text, re.IGNORECASE | re.DOTALL)
        if m: return self._finalize(m.group(1))

        for prefix in (r"final\s+sql\s*query\s*:", r"final\s+sql\s*:",
                       r"sql\s+query\s*:", r"sql\s*:", r"answer\s*:", r"query\s*:"):
            m = re.search(prefix, text, re.IGNORECASE)
            if m:
                sql = self._first_select(text[m.end():].strip())
                if sql: return self._finalize(sql)

        select_lines = [ln.strip() for ln in text.splitlines()
                        if re.match(r"SELECT\b", ln.strip(), re.IGNORECASE)]
        if select_lines:
            return self._finalize(select_lines[-1])

        sql = self._first_select(text)
        if sql: return self._finalize(sql)
        return ""

    def _first_select(self, text: str) -> str:
        m = re.search(r"(SELECT\b.+?)(?:\n{2,}|\Z)", text, re.IGNORECASE | re.DOTALL)
        if m: return m.group(1).strip()
        m = re.search(r"(SELECT\b[^;]*)", text, re.IGNORECASE | re.DOTALL)
        if m: return m.group(1).strip()
        return ""

    def _finalize(self, sql: str) -> str:
        if not sql: return ""
        sql = sql.split("\n\n")[0]
        sql = sql.rstrip(";").strip()
        sql = re.sub(
            r"\s+\b(But|However|Note|Therefore|Also|Alternatively|Wait|This)\b.*$",
            "", sql, flags=re.IGNORECASE | re.DOTALL)
        sql = sql.replace("`", "")
        sql = " ".join(sql.split()).strip()
        if not re.match(r"^SELECT\b", sql, re.IGNORECASE):
            return ""
        # Reject truncated SQL without FROM
        if not re.search(r"\bFROM\b", sql, re.IGNORECASE):
            logger.warning(f"Rejected truncated SQL (no FROM): {sql!r}")
            return ""
        return sql

    # ──────────────────────────────────────────────────────────────────────────
    # Schema helpers
    # ──────────────────────────────────────────────────────────────────────────

    def _get_schema_string(self, db_path: str) -> str:
        """
        Build the schema block shown to the model. Beyond table/column names
        and foreign keys, this also samples a few distinct values per TEXT
        column directly from the database — this is what lets the model
        discover, on its own and for ANY database, quirks like a column
        named 'Make' actually holding full model-like strings, instead of
        relying on a hand-written note that would only cover the one
        database someone happened to notice and write a note for.
        """
        try:
            schema_obj = load_schema(db_path)
            conn = sqlite3.connect(db_path)
            cursor = conn.cursor()

            lines = []
            for table, cols in schema_obj.schema.items():
                lines.append(f"Table: {table}")
                lines.append(f"Columns: {', '.join(cols)}")

                sample_lines = self._get_sample_values(cursor, table)
                if sample_lines:
                    lines.append("Sample values:")
                    lines.extend(sample_lines)
                lines.append("")

            cursor.execute("SELECT name FROM sqlite_master WHERE type='table'")
            tables = [r[0] for r in cursor.fetchall()]
            fk_lines = []
            for table in tables:
                cursor.execute(f"PRAGMA foreign_key_list({table})")
                for fk in cursor.fetchall():
                    fk_lines.append(f"  {table}.{fk[3]} → {fk[2]}.{fk[4]}")
            conn.close()
            if fk_lines:
                lines.append("Foreign Keys (these are the ONLY direct table "
                              "relationships — tables not listed together here "
                              "must be joined through an intermediate table, "
                              "see rule 21):")
                lines.extend(fk_lines)
            return "\n".join(lines)
        except Exception as e:
            logger.error(f"Error loading schema: {e}")
            return ""

    def _get_sample_values(
        self, cursor: sqlite3.Cursor, table: str,
        max_cols: int = 6, max_values: int = 3, max_value_len: int = 40,
    ) -> List[str]:
        """Sample a few distinct values for each TEXT/VARCHAR/CHAR column of
        `table`, capped so the schema block doesn't blow up on wide tables.
        Silently skips a column/table on any error (missing table, locked
        db, binary/blob content, etc) — this is a best-effort aid for the
        prompt, not something generation should ever hard-fail on."""
        try:
            cursor.execute(f'PRAGMA table_info("{table}")')
            columns = cursor.fetchall()
        except Exception:
            return []

        text_cols = [
            col[1] for col in columns
            if any(t in (col[2] or "").upper() for t in ("CHAR", "TEXT", "CLOB"))
        ][:max_cols]

        lines = []
        for col in text_cols:
            try:
                cursor.execute(
                    f'SELECT DISTINCT "{col}" FROM "{table}" '
                    f'WHERE "{col}" IS NOT NULL LIMIT {max_values}'
                )
                values = [str(r[0])[:max_value_len] for r in cursor.fetchall() if r[0] is not None]
            except Exception:
                continue
            if values:
                shown = ", ".join(f"'{v}'" for v in values)
                lines.append(f"  {table}.{col}: {shown}")
        return lines

    def _get_minimal_schema_string(self, db_path: str) -> str:
        try:
            conn   = sqlite3.connect(db_path)
            cursor = conn.cursor()
            cursor.execute("SELECT name FROM sqlite_master WHERE type='table'")
            tables = [r[0] for r in cursor.fetchall()]
            lines  = []
            for table in tables:
                cursor.execute(f"PRAGMA table_info({table})")
                cols = [r[1] for r in cursor.fetchall()]
                lines.append(f"{table}: {', '.join(cols)}")
            conn.close()
            return "\n".join(lines)
        except Exception as e:
            logger.error(f"Minimal schema extraction failed: {e}")
            return ""

    def _normalize_for_spider(self, sql: str) -> str:
        if not sql: return sql
        sql = re.sub(r"\bINNER\s+JOIN\b",         "JOIN",       sql, flags=re.IGNORECASE)
        sql = re.sub(r"\bLEFT\s+OUTER\s+JOIN\b",  "LEFT JOIN",  sql, flags=re.IGNORECASE)
        sql = re.sub(r"\bRIGHT\s+OUTER\s+JOIN\b", "RIGHT JOIN", sql, flags=re.IGNORECASE)
        sql = sql.rstrip(";").strip()
        sql = " ".join(sql.split())
        return sql