import React, { useState } from "react";
import { Card, Input, Button, List, Tag, Space, message } from "antd";
import { SearchOutlined } from "@ant-design/icons";
import { searchKnowledge, type KnowledgeDoc } from "../services/api";

const KnowledgeSearch: React.FC = () => {
  const [query, setQuery] = useState("");
  const [loading, setLoading] = useState(false);
  const [results, setResults] = useState<KnowledgeDoc[]>([]);

  const handleSearch = async () => {
    if (!query.trim()) {
      message.warning("请输入搜索关键词");
      return;
    }
    setLoading(true);
    try {
      const res = await searchKnowledge(query, 10);
      setResults(res.results);
    } catch (err: any) {
      message.error(err.message || "搜索失败");
    } finally {
      setLoading(false);
    }
  };

  return (
    <Space direction="vertical" size="large" style={{ width: "100%" }}>
      <Card bordered={false}>
        <Input.Group compact>
          <Input
            size="large"
            placeholder="搜索知识库: 因子挖掘、Alpha研究、论文笔记..."
            style={{ width: "calc(100% - 120px)" }}
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            onPressEnter={handleSearch}
          />
          <Button
            type="primary"
            size="large"
            icon={<SearchOutlined />}
            loading={loading}
            onClick={handleSearch}
            style={{ width: 120 }}
          >
            搜索
          </Button>
        </Input.Group>
      </Card>

      <Card title={`搜索结果 (${results.length} 条)`} bordered={false}>
        {results.length === 0 ? (
          <p style={{ color: "#94a3b8", textAlign: "center", padding: 40 }}>
            输入关键词开始搜索 IMA 知识库
          </p>
        ) : (
          <List
            dataSource={results}
            renderItem={(doc) => (
              <List.Item>
                <List.Item.Meta
                  title={
                    <Space>
                      <span style={{ color: "#f1f5f9" }}>{doc.title}</span>
                      <Tag>{doc.category}</Tag>
                      <Tag color="blue">{(doc.similarity * 100).toFixed(1)}%</Tag>
                    </Space>
                  }
                  description={doc.content.slice(0, 200)}
                />
              </List.Item>
            )}
            pagination={false}
          />
        )}
      </Card>
    </Space>
  );
};

export default KnowledgeSearch;
