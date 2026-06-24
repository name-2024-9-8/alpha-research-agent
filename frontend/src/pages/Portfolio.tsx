import React, { useState, useEffect } from "react";
import { Card, Table, Tag, Button, Space, message, Row, Col, Statistic, Descriptions, Select } from "antd";
import { TeamOutlined, PlayCircleOutlined } from "@ant-design/icons";
import type { ColumnsType } from "antd/es/table";
import { PieChart, Pie, Cell, Legend, ResponsiveContainer } from "recharts";
import { fetchAlphas, optimizePortfolio, type AlphaExpression, type PortfolioResult } from "../services/api";

const COLORS = ["#3b82f6", "#22c55e", "#f59e0b", "#ef4444", "#a855f7", "#06b6d4", "#ec4899"];

const Portfolio: React.FC = () => {
  const [alphas, setAlphas] = useState<AlphaExpression[]>([]);
  const [selectedIds, setSelectedIds] = useState<string[]>([]);
  const [loading, setLoading] = useState(false);
  const [optimizing, setOptimizing] = useState(false);
  const [result, setResult] = useState<PortfolioResult | null>(null);

  useEffect(() => {
    loadAlphas();
  }, []);

  const loadAlphas = async () => {
    setLoading(true);
    try {
      const res = await fetchAlphas({ limit: 100 });
      setAlphas(res.alphas);
    } catch (err: any) {
      message.error(err.message);
    } finally {
      setLoading(false);
    }
  };

  const handleOptimize = async () => {
    if (selectedIds.length < 2) {
      message.warning("至少选择 2 个 Alpha");
      return;
    }
    setOptimizing(true);
    try {
      const res = await optimizePortfolio({
        alphas: selectedIds,
        max_weight: 0.25,
        long_short: true,
      });
      setResult(res);
      message.success("组合优化完成");
    } catch (err: any) {
      message.error(err.message || "优化失败");
    } finally {
      setOptimizing(false);
    }
  };

  const selectedAlphas = alphas.filter((a) => selectedIds.includes(a.id!));

  const pieData = result
    ? Object.entries(result.allocation).map(([alpha_id, weight]) => {
        const alpha = alphas.find((a) => a.id === alpha_id);
        return { name: alpha_id, value: weight, expression: alpha?.expression || "" };
      })
    : [];

  const columns: ColumnsType<AlphaExpression> = [
    {
      title: "",
      dataIndex: "select",
      width: 50,
      render: (_, record) => (
        <input
          type="checkbox"
          checked={selectedIds.includes(record.id!)}
          onChange={(e) => {
            if (e.target.checked && !selectedIds.includes(record.id!)) {
              setSelectedIds([...selectedIds, record.id!]);
            } else {
              setSelectedIds(selectedIds.filter((id) => id !== record.id));
            }
          }}
        />
      ),
    },
    { title: "ID", dataIndex: "id", width: 80, render: (id: string) => <Tag color="blue">{id}</Tag> },
    { title: "表达式", dataIndex: "expression", ellipsis: true, render: (e: string) => <code style={{ color: "#38bdf8" }}>{e}</code> },
    { title: "Fitness", dataIndex: "fitness", width: 100, render: (v: number) => v?.toFixed(4) || "-" },
  ];

  return (
    <Space direction="vertical" size="large" style={{ width: "100%" }}>
      <Card title="选择 Alpha" bordered={false}>
        <Table
          columns={columns}
          dataSource={alphas}
          rowKey={(r) => r.id || r.expression}
          loading={loading}
          pagination={{ pageSize: 10 }}
          size="small"
        />
        <div style={{ marginTop: 16, textAlign: "right" }}>
          <Space>
            <span style={{ color: "#94a3b8" }}>已选 {selectedIds.length} 个</span>
            <Button
              type="primary"
              icon={<PlayCircleOutlined />}
              loading={optimizing}
              disabled={selectedIds.length < 2}
              onClick={handleOptimize}
            >
              优化组合
            </Button>
          </Space>
        </div>
      </Card>

      {result && (
        <>
          <Row gutter={16}>
            <Col span={8}>
              <Card title="优化结果" bordered={false}>
                <Row gutter={16}>
                  <Col span={12}>
                    <Statistic title="预期 Sharpe" value={result.expected_sharpe} precision={4} />
                  </Col>
                  <Col span={12}>
                    <Statistic title="分散比率" value={result.diversification_ratio} precision={4} />
                  </Col>
                  <Col span={12}>
                    <Statistic title="方法" value={result.method} />
                  </Col>
                </Row>
              </Card>
            </Col>
            <Col span={16}>
              <Card title="权重分布" bordered={false}>
                <ResponsiveContainer width="100%" height={200}>
                  <PieChart>
                    <Pie
                      data={pieData}
                      cx="50%"
                      cy="50%"
                      innerRadius={50}
                      outerRadius={80}
                      paddingAngle={2}
                      dataKey="value"
                    >
                      {pieData.map((_entry, index) => (
                        <Cell key={`cell-${index}`} fill={COLORS[index % COLORS.length]} />
                      ))}
                    </Pie>
                    <Legend
                      formatter={(value: string) => {
                        const item = pieData.find((p) => p.name === value);
                        return item ? `${value} (${item.value.toFixed(2)})` : value;
                      }}
                    />
                  </PieChart>
                </ResponsiveContainer>
              </Card>
            </Col>
          </Row>

          <Card title="分配明细" bordered={false}>
            <Descriptions bordered column={2} size="small">
              {Object.entries(result.allocation).map(([id, w]) => {
                const alpha = alphas.find((a) => a.id === id);
                return (
                  <Descriptions.Item key={id} label={`${id} (${alpha?.expression?.slice(0, 30) || ""})`}>
                    <Tag color="blue">{(w * 100).toFixed(1)}%</Tag>
                    <span style={{ marginLeft: 8 }}>风险贡献: {(result.risk_contributions[id] || 0).toFixed(4)}</span>
                  </Descriptions.Item>
                );
              })}
            </Descriptions>
          </Card>
        </>
      )}
    </Space>
  );
};

export default Portfolio;
