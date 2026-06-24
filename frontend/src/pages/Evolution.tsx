import React, { useState, useEffect } from "react";
import { Card, Form, InputNumber, Button, Table, Tag, Space, message, Row, Col, Statistic } from "antd";
import { ClusterOutlined, PlayCircleOutlined } from "@ant-design/icons";
import type { ColumnsType } from "antd/es/table";
import { LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer } from "recharts";
import { fetchAlphas, evolveAlphas, type AlphaExpression, type EvolveResult } from "../services/api";

const Evolution: React.FC = () => {
  const [form] = Form.useForm();
  const [population, setPopulation] = useState<AlphaExpression[]>([]);
  const [loading, setLoading] = useState(false);
  const [evolving, setEvolving] = useState(false);
  const [result, setResult] = useState<EvolveResult | null>(null);
  const [chartData, setChartData] = useState<any[]>([]);

  useEffect(() => {
    loadPopulation();
  }, []);

  const loadPopulation = async () => {
    setLoading(true);
    try {
      const res = await fetchAlphas({ limit: 50 });
      setPopulation(res.alphas.filter((a) => a.fitness !== undefined));
    } catch (err: any) {
      message.error(err.message);
    } finally {
      setLoading(false);
    }
  };

  const handleEvolve = async () => {
    if (population.length < 2) {
      message.warning("至少需要 2 个 Alpha 才能运行进化");
      return;
    }
    setEvolving(true);
    try {
      const values = form.getFieldsValue();
      const res = await evolveAlphas({
        population: population.slice(0, values.pop_size || 20),
        generations: values.generations || 10,
      });
      setResult(res);

      // Chart data
      setChartData(
        res.generation_history.map((g: any, i: number) => ({
          generation: g.generation ?? i,
          fitness: g.best_fitness ?? 0,
          avg: g.avg_fitness ?? 0,
          diversity: g.diversity ?? 0,
        }))
      );

      message.success("进化完成");
    } catch (err: any) {
      message.error(err.message || "进化失败");
    } finally {
      setEvolving(false);
    }
  };

  const popColumns: ColumnsType<AlphaExpression> = [
    { title: "ID", dataIndex: "id", width: 80, render: (id: string) => <Tag color="blue">{id}</Tag> },
    { title: "表达式", dataIndex: "expression", ellipsis: true, render: (e: string) => <code style={{ color: "#38bdf8" }}>{e}</code> },
    { title: "Fitness", dataIndex: "fitness", width: 100, render: (v: number) => v?.toFixed(4) || "-" },
  ];

  return (
    <Space direction="vertical" size="large" style={{ width: "100%" }}>
      <Row gutter={16}>
        <Col span={16}>
          <Card title="进化配置" bordered={false}>
            <Form form={form} layout="vertical" initialValues={{ generations: 10, pop_size: 20 }}>
              <Form.Item label="进化代数" name="generations" initialValue={10}>
                <InputNumber min={1} max={100} style={{ width: "100%" }} />
              </Form.Item>
              <Form.Item label="种群大小" name="pop_size" initialValue={20}>
                <InputNumber min={2} max={100} style={{ width: "100%" }} />
              </Form.Item>
              <Form.Item wrapperCol={{ offset: 0 }}>
                <Button
                  type="primary"
                  icon={<PlayCircleOutlined />}
                  loading={evolving}
                  onClick={handleEvolve}
                  disabled={population.length < 2}
                  size="large"
                >
                  运行进化 ({population.length} 个候选)
                </Button>
              </Form.Item>
            </Form>
          </Card>
        </Col>
        <Col span={8}>
          <Card bordered={false}>
            <Statistic title="种群大小" value={population.length} prefix={<ClusterOutlined />} />
          </Card>
        </Col>
      </Row>

      <Card title="候选 Alpha 列表" bordered={false} loading={loading}>
        <Table
          columns={popColumns}
          dataSource={population}
          rowKey={(r) => r.id || r.expression}
          pagination={{ pageSize: 10 }}
          size="small"
        />
      </Card>

      {result && (
        <>
          <Card title="进化结果" bordered={false}>
            <Row gutter={16}>
              <Col span={6}>
                <Statistic title="最佳 Fitness" value={result.best_alpha.fitness} precision={4} />
              </Col>
              <Col span={6}>
                <Statistic title="变异数" value={result.mutations_applied} />
              </Col>
              <Col span={6}>
                <Statistic title="交叉数" value={result.crossovers_applied} />
              </Col>
              <Col span={6}>
                <Statistic title="最佳表达式" value={result.best_alpha.expression.slice(0, 40)} />
              </Col>
            </Row>
          </Card>

          {chartData.length > 0 && (
            <Card title="进化历程" bordered={false}>
              <ResponsiveContainer width="100%" height={300}>
                <LineChart data={chartData}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#334155" />
                  <XAxis dataKey="generation" tick={{ fill: "#94a3b8" }} />
                  <YAxis tick={{ fill: "#94a3b8" }} />
                  <Tooltip contentStyle={{ background: "#1e293b", border: "1px solid #334155" }} />
                  <Line type="monotone" dataKey="fitness" stroke="#3b82f6" name="最佳" dot={false} />
                  <Line type="monotone" dataKey="avg" stroke="#22c55e" name="平均" dot={false} />
                </LineChart>
              </ResponsiveContainer>
            </Card>
          )}
        </>
      )}
    </Space>
  );
};

export default Evolution;
