import React, { useEffect, useState } from "react";
import { Card, Row, Col, Statistic, Button, Space, Tag, Progress } from "antd";
import {
  DashboardOutlined,
  ExperimentOutlined,
  ThunderboltOutlined,
  ClusterOutlined,
} from "@ant-design/icons";
import { fetchDashboardStats, fetchAlphas } from "../services/api";

const Dashboard: React.FC = () => {
  const [stats, setStats] = useState<any>(null);
  const [alphas, setAlphas] = useState<any[]>([]);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    Promise.all([fetchDashboardStats(), fetchAlphas({ limit: 5 })])
      .then(([s]) => {
        setStats(s);
        setLoading(false);
      })
      .catch(() => setLoading(false));
  }, []);

  return (
    <Space direction="vertical" size="large" style={{ width: "100%" }}>
      <Row gutter={[16, 16]}>
        <Col xs={24} sm={12} lg={6}>
          <Card loading={loading} bordered={false}>
            <Statistic
              title="Alpha 总数"
              value={stats?.total_alphas_generated ?? 0}
              prefix={<ExperimentOutlined />}
              valueStyle={{ color: "#3b82f6" }}
            />
          </Card>
        </Col>
        <Col xs={24} sm={12} lg={6}>
          <Card loading={loading} bordered={false}>
            <Statistic
              title="回测次数"
              value={stats?.total_backtests_run ?? 0}
              prefix={<ThunderboltOutlined />}
              valueStyle={{ color: "#22c55e" }}
            />
          </Card>
        </Col>
        <Col xs={24} sm={12} lg={6}>
          <Card bordered={false}>
            <Statistic
              title="快捷入口"
              value={4}
              prefix={<DashboardOutlined />}
              valueStyle={{ color: "#a855f7" }}
            />
          </Card>
        </Col>
        <Col xs={24} sm={12} lg={6}>
          <Card bordered={false}>
            <Statistic title="系统版本" value="v0.2" />
          </Card>
        </Col>
      </Row>

      <Row gutter={[16, 16]}>
        <Col span={24}>
          <Card title="快速操作" bordered={false}>
            <Space size="middle">
              <Button type="primary" size="large" icon={<ExperimentOutlined />}>
                生成 Alpha
              </Button>
              <Button size="large" icon={<ClusterOutlined />}>
                运行进化
              </Button>
              <Button size="large">组合优化</Button>
              <Button size="large">知识库搜索</Button>
            </Space>
          </Card>
        </Col>
      </Row>

      <Row gutter={[16, 16]}>
        <Col span={24}>
          <Card title="最近生成的 Alpha" bordered={false}>
            {alphas.length === 0 ? (
              <p style={{ color: "#94a3b8" }}>暂无数据，请先通过"Alpha 生成"页面创建 Alpha。</p>
            ) : (
              <div>
                {alphas.map((a) => (
                  <div
                    key={a.id}
                    style={{
                      padding: "8px 0",
                      borderBottom: "1px solid #334155",
                      display: "flex",
                      justifyContent: "space-between",
                      alignItems: "center",
                    }}
                  >
                    <div>
                      <code style={{ color: "#3b82f6" }}>{a.expression}</code>
                      <span style={{ marginLeft: 12, color: "#94a3b8", fontSize: 12 }}>
                        {a.id}
                      </span>
                    </div>
                    <Space>
                      <Tag color={a.region === "China" ? "blue" : "green"}>{a.region}</Tag>
                      <Tag>{a.universe}</Tag>
                      <Tag color={a.stage === "qualified" ? "gold" : "default"}>{a.stage}</Tag>
                    </Space>
                  </div>
                ))}
              </div>
            )}
          </Card>
        </Col>
      </Row>
    </Space>
  );
};

export default Dashboard;
