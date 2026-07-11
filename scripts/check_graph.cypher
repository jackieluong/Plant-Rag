// check_graph.cypher
// ------------------
// Diagnostic queries to verify graph integrity.
// Run these in Neo4j Browser (http://localhost:7474) one by one.


// 1. Node counts per label
MATCH (n)
WHERE NOT n:Community
RETURN labels(n)[0] AS label, count(n) AS count
ORDER BY count DESC;


// 2. Duplicate nodes (same label + name appearing more than once)
MATCH (n)
WHERE n:Disease OR n:Pathogen OR n:Treatment
   OR n:Crop    OR n:Symptom  OR n:Pest
WITH labels(n)[0] AS label, toLower(n.name) AS name, count(n) AS cnt
WHERE cnt > 1
RETURN label, name, cnt
ORDER BY cnt DESC;


// 3. Duplicate relationships (same src → type → dst more than once)
MATCH (a)-[r]->(b)
WITH a.name AS src, type(r) AS rel, b.name AS dst, count(r) AS cnt
WHERE cnt > 1
RETURN src, rel, dst, cnt
ORDER BY cnt DESC
LIMIT 20;


// 4. Relationship counts per type
MATCH ()-[r]->()
RETURN type(r) AS relationship, count(r) AS count
ORDER BY count DESC;


// 5. Nodes missing summary (not yet processed by ElementSummarizer)
MATCH (n)
WHERE (n:Disease OR n:Pathogen OR n:Treatment
    OR n:Crop    OR n:Symptom  OR n:Pest)
  AND n.summary IS NULL
  AND size(coalesce(n.descriptions, [])) = 0
RETURN labels(n)[0] AS label, n.name AS name
ORDER BY label, name;


// 6. Isolated nodes (no relationships at all)
MATCH (n)
WHERE (n:Disease OR n:Pathogen OR n:Treatment
    OR n:Crop    OR n:Symptom  OR n:Pest)
  AND NOT (n)--()
RETURN labels(n)[0] AS label, n.name AS name
ORDER BY label, name;


// 7. Community membership check
MATCH (n)-[:BELONGS_TO_COMMUNITY]->(c:Community)
RETURN c.community_id AS community_id, c.size AS size,
       collect(n.name) AS members
ORDER BY community_id;
