import React, { useState } from "react";
import { Card, Form, Input, Select, Button, Table, Tag, Space, message } from "antd";
import type { ColumnsType } from "antd/es/table";
import {
  ExperimentOutlined,
  ReloadOutlined,
} from "@ant-design/icons";
import { generateAlpha, type AlphaExpression, type GenerateAlphaParams } from "../services/api";

const regions = [
  { value: "USA", label: "美国" },
  { value: "China", label: "中国" },
  { value: "Japan", label: "日本" },
  { value: "Korea", label: "韩国" },
  { value: "India", label: "印度" },
  { value: "Global", label: "全球" },
];

const universes = [
  { value: "USA_3000", label: "USA 3000" },
  { value: "USA_1000", label: "USA 1000" },
  { value: "USA_500", label: "USA 500" },
  { value: "CHINA_5000", label: "CHINA 5000" },
  { value: "CHINA_TOP500", label: "CHINA TOP500" },
  { value: "JAPAN_1500", label: "JAPAN 1500" },
];

const marketRegimes = [
  { value: "bull", label: "牛市" },
  { value: "bear", label: "熊市" },
  { value: "sideways", label: "震荡" },
  { value: "high_vol", label: "高波动" },
  { value: "transition", label: "过渡期" },
];

const AlphaGeneration: React.FC = () => {
  const [form] = Form.useForm();
  const [loading, setLoading] = useState(false);
  const [results, setResults] = useState<AlphaExpression[]>([]);

  const handleSubmit = async () => {
    setLoading(true);
    try {
      const values = await form.validateFields();
      const params: GenerateAlphaParams = {
        region: values.region,
        universe: values.universe,
        hypothesis: values.hypothesis || "",
        max_count: values.max_count || 10,
        exclude_expressions: values.exclude || [],
        knowledge_query: values.knowledge_query || "",
        market_regime: values.market_regime,
      };
      const res = await generateAlpha(params);
      setResults(res.alphas);
      message.success(`成功生成 ${res.alphas.length} 个 Alpha 表达式`);
    } catch (err: any) {
      message.error(err.response?.data?.detail || err.message || "生成失败");
    } finally {
      setLoading(false);
    }
  };

  const columns: ColumnsType<AlphaExpression> = [
    {
      title: "ID",
      dataIndex: "id",
      width: 80,
      render: (id: string) => <Tag color="blue">{id}</Tag>,
    },
    {
      title: "表达式",
      dataIndex: "expression",
      ellipsis: true,
      render: (expr: string) => <code style={{ color: "#38bdf8" }}>{expr}</code>,
    },
    { title: "假设", dataIndex: "hypothesis", ellipsis: true },
    { title: "解释", dataIndex: "logic_explanation", ellipsis: true },
    {
      title: "Fitness",
      dataIndex: "fitness",
      width: 100,
      render: (v: number) => v?.toFixed(4) || "-",
    },
    {
      title: "阶段",
      dataIndex: "stage",
      width: 100,
      render: (stage: string) => (
        <Tag color={stage === "qualified" ? "gold" : "default"}>{stage}</Tag>
      ),
    },
  ];

  return (
    <Space direction="vertical" size="large" style={{ width: "100%" }}>
      <Card title="Alpha 生成配置" bordered={false}>
        <Form
          form={form}
          layout="vertical"
          initialValues={{ region: "USA", universe: "USA_3000", max_count: 10, market_regime: "sideways" }}
        >
          <Form.Item label="研究假设 (Hypothesis)" name="hypothesis">
            <Input.TextArea rows={2} placeholder="例如：均值回归策略在低波动市场中表现更好" />
          </Form.Item>
          <Form.Item label="知识库检索" name="knowledge_query">
            <Input placeholder="搜索相关研究文献..." />
          </Form.Item>
          <Form.Item label="市场状态" name="market_regime">
            <Select options={marketRegimes} />
          </Form.Item>
          <Form.Item required label="市场区域" name="region">
            <Select options={regions} />
          </Form.Item>
          <Form.Item required label="股票池" name="universe">
            <Select options={universes} />
          </Form.Item>
          <Form.Item label="生成数量" name="max_count" initialValue={10}>
            <Input type="number" min={1} max={50} />
          </Form.Item>
          <Form.Item wrapperCol={{ offset: 0 }}>
            <Space>
              <Button
                type="primary"
                icon={<ExperimentOutlined />}
                loading={loading}
                onClick={handleSubmit}
                size="large"
              >
                生成 Alpha
              </Button>
              <Button
                icon={<ReloadOutlined />}
                onClick={() => form.resetFields()}
              >
                重置
              </Button>
            </Space>
          </Form.Item>
        </Form>
      </Card>

      {results.length > 0 && (
        <Card
          title={`生成结果 (${results.length} 个)`}
          bordered={false}
          extra={
            <Button
              type="link"
              danger
              onClick={() => setResults([])}
            >
              清空
            </Button>
          }
        >
          <Table
            columns={columns}
            dataSource={results}
            rowKey={(r) => r.id || r.expression}
            pagination={{ pageSize: 10 }}
            scroll={{ x: 800 }}
          />
        </Card>
      )}
    </Space>
  );
};

export default AlphaGeneration;
