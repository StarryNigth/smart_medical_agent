// ============================================================
// 智慧问诊Agent系统 - Neo4j Schema 初始化脚本
// 本文件由 src/knowledge_graph/schema.py 自动生成（单一事实来源 R1），请勿手改。
// 用法：python -m src.knowledge_graph.schema_manager init
//      或 cypher-shell -u neo4j -p <password> -f scripts/schema.cypher
// 节点类型 8 种；关系类型 12 种；唯一约束 7 条；普通索引 8 条
// ============================================================

CREATE CONSTRAINT disease_name_unique IF NOT EXISTS FOR (n:Disease) REQUIRE n.name IS UNIQUE;
CREATE CONSTRAINT symptom_name_unique IF NOT EXISTS FOR (n:Symptom) REQUIRE n.name IS UNIQUE;
CREATE CONSTRAINT medication_name_unique IF NOT EXISTS FOR (n:Medication) REQUIRE n.name IS UNIQUE;
CREATE CONSTRAINT department_name_unique IF NOT EXISTS FOR (n:Department) REQUIRE n.name IS UNIQUE;
CREATE CONSTRAINT bodypart_name_unique IF NOT EXISTS FOR (n:BodyPart) REQUIRE n.name IS UNIQUE;
CREATE CONSTRAINT examination_name_unique IF NOT EXISTS FOR (n:Examination) REQUIRE n.name IS UNIQUE;
CREATE CONSTRAINT food_name_unique IF NOT EXISTS FOR (n:Food) REQUIRE n.name IS UNIQUE;
CREATE INDEX disease_icd_code_idx IF NOT EXISTS FOR (n:Disease) ON (n.icd_code);
CREATE INDEX symptom_severity_idx IF NOT EXISTS FOR (n:Symptom) ON (n.severity);
CREATE INDEX medication_category_idx IF NOT EXISTS FOR (n:Medication) ON (n.category);
CREATE INDEX department_parent_department_idx IF NOT EXISTS FOR (n:Department) ON (n.parent_department);
CREATE INDEX bodypart_system_idx IF NOT EXISTS FOR (n:BodyPart) ON (n.system);
CREATE INDEX examination_type_idx IF NOT EXISTS FOR (n:Examination) ON (n.type);
CREATE INDEX food_type_idx IF NOT EXISTS FOR (n:Food) ON (n.type);
CREATE INDEX precaution_category_idx IF NOT EXISTS FOR (n:Precaution) ON (n.category);
