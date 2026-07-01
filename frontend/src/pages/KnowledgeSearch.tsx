import React, { useState, useEffect } from "react";
import { Card, Input, Button, List, Tag, Space, message, Tabs, Typography, Alert, Row, Col, Statistic } from "antd";
import { SearchOutlined, ThunderboltOutlined, BookOutlined } from "@ant-design/icons";
import { searchKnowledge, fetchLearnedPatterns, type KnowledgeDoc } from "../services/api";

const { Title, Text } = Typography;

const KnowledgeSearch: React.FC = () => {
  const [query, setQuery] = useState("");
  const [loading, setLoading] = useState(false);
  const [results, setResults] = useState<KnowledgeDoc[]>([]);
  const [patternsLoading, setPatternsLoading] = useState(false);
  const [patterns, setPatterns] = useState<string[]>([]);
  const [patternStats, setPatternStats] = useState<any>(null);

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

  const handleLoadPatterns = async () => {
    setPatternsLoading(true);
    try {
      const res = await fetchLearnedPatterns();
      setPatterns(res.patterns || []);
      setPatternStats(res.stats || null);
    } catch (err: any) {
      message.error(err.message || "加载失败");
    } finally {
      setPatternsLoading(false);
    }
  };

  const searchTab = {
    key: "search",
    label: <><SearchOutlined /> 知识库搜索</>,
    children: (
      <Space direction="vertical" style={{ width: "100%" }} size="large">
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
                    description={doc.content.slice(0, 300)}
                  />
                </List.Item>
              )}
              pagination={{ pageSize: 10 }}
            />
          )}
        </Card>
      </Space>
    ),
  };

  const patternsTab = {
    key: "patterns",
    label: <><ThunderboltOutlined /> 学习模式</>,
    children: (
      <Space direction="vertical" style={{ width: "100%" }} size="large">
        <Alert
          type="info"
          message="Alpha Memory Patterns"
          description="基于历史 Alpha 的成功/失败经验自动提取的学习模式，用于指导新 Alpha 生成。"
          showIcon
        />

        {patternStats && (
          <Row gutter={16}>
            <Col span={6}><Card bordered={false}><Statistic title="记忆条目" value={patternStats.total_memories || 0} /></Card></Col>
            <Col span={6}><Card bordered={false}><Statistic title="成功" value={patternStats.outcomes?.success || 0} valueStyle={{ color: "#22c55e" }} /></Card></Col>
            <Col span={6}><Card bordered={false}><Statistic title="失败" value={patternStats.outcomes?.failure || 0} valueStyle={{ color: "#ef4444" }} /></Card></Col>
            <Col span={6}><Card bordered={false}><Statistic title="学习模式" value={patternStats.total_patterns || 0} /></Card></Col>
          </Row>
        )}

        <Card title="Learned Patterns" bordered={false} loading={patternsLoading}>
          <Button type="primary" icon={<ThunderboltOutlined />} onClick={handleLoadPatterns} style={{ marginBottom: 16 }}>
            Load Patterns
          </Button>
          {patterns.length === 0 ? (
            <p style={{ color: "#94a3b8", textAlign: "center", padding: 40 }}>点击 "Load Patterns" 加载学习模式</p>
          ) : (
            <List
              dataSource={patterns}
              renderItem={(pattern) => (
                <List.Item>
                  <List.Item.Meta
                    avatar={<BookOutlined style={{ fontSize: 20, color: "#6366f1" }} />}
                    title={<span style={{ color: "#e2e8f0" }}>{pattern}</span>}
                  />
                </List.Item>
              )}
              pagination={false}
            />
          )}
        </Card>
      </Space>
    ),
  };

  return (
    <Card style={{ borderRadius: 8 }}>
      <Tabs defaultActiveKey="search" items={[searchTab, patternsTab]} />
    </Card>
  );
};

export default KnowledgeSearch;
