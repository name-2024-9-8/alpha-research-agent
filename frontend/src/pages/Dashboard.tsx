import React, { useEffect, useState } from "react";
import { Card, Row, Col, Statistic, Button, Space, Tag, Progress, Typography, Alert } from "antd";
import {
  DashboardOutlined,
  ExperimentOutlined,
  ThunderboltOutlined,
  ClusterOutlined,
  RobotOutlined,
  BranchesOutlined,
  MedicineBoxOutlined,
  FundOutlined,
  ArrowRightOutlined,
} from "@ant-design/icons";
import { fetchDashboardStats, runPipeline } from "../services/api";

const { Title } = Typography;

const Dashboard: React.FC = () => {
  const [stats, setStats] = useState<any>(null);
  const [loading, setLoading] = useState(true);
  const [pipelineRunning, setPipelineRunning] = useState(false);

  useEffect(() => {
    fetchDashboardStats()
      .then((s) => { setStats(s); setLoading(false); })
      .catch(() => setLoading(false));
  }, []);

  const runFullPipeline = async () => {
    setPipelineRunning(true);
    try {
      await runPipeline({
        hypothesis: "Volume anomaly predicts short-term reversal",
        region: "USA",
        universe: "USA_3000",
        max_count: 10,
        min_ic_ir_threshold: 0.03,
        do_critic: true,
        do_evolve: false,
        do_predict: true,
        data_source: "synthetic",
        backtest_mode: "local",
      });
    } finally {
      setPipelineRunning(false);
    }
  };

  const stageCounts = stats?.alphas_by_stage || {};

  return (
    <Space direction="vertical" size="large" style={{ width: "100%" }}>
      {/* Hero Banner */}
      <Card style={{ background: "linear-gradient(135deg, #1e1b4b 0%, #0f172a 100%)", border: "1px solid #312e81" }}>
        <Row align="middle" gutter={24}>
          <Col flex="auto">
            <Title level={3} style={{ color: "#c7d2fe", margin: 0 }}>
              AI Alpha Research Factory v2.0
            </Title>
            <p style={{ color: "#818cf8", margin: "8px 0 0" }}>
              Multi-Agent System · 8 Specialized Agents · Full Pipeline Orchestration
            </p>
          </Col>
          <Col>
            <Button
              type="primary"
              size="large"
              loading={pipelineRunning}
              icon={<RobotOutlined />}
              onClick={runFullPipeline}
              style={{ background: "#6366f1", borderColor: "#6366f1" }}
            >
              Run Full Pipeline
            </Button>
          </Col>
        </Row>
      </Card>

      {/* Agent Status */}
      <Alert
        type="info"
        showIcon
        message="Active Agents"
        description="Market Analyst · Research Scientist · Alpha Generator · Backtest Agent · Critic · Alpha Doctor · Evolution Agent · Portfolio Agent"
        style={{ borderRadius: 8 }}
      />

      {/* Stats Grid */}
      <Row gutter={[16, 16]}>
        <Col xs={24} sm={12} lg={6}>
          <Card loading={loading} bordered={false}>
            <Statistic
              title="Alpha 总数"
              value={stats?.total_alphas_generated ?? 0}
              prefix={<ExperimentOutlined />}
              valueStyle={{ color: "#6366f1" }}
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
          <Card loading={loading} bordered={false}>
            <Statistic
              title="版本追踪"
              value={stats?.version_control?.tracked_alphas ?? 0}
              prefix={<BranchesOutlined />}
              valueStyle={{ color: "#f59e0b" }}
            />
          </Card>
        </Col>
        <Col xs={24} sm={12} lg={6}>
          <Card loading={loading} bordered={false}>
            <Statistic
              title="系统版本"
              value="v2.0"
              prefix={<DashboardOutlined />}
              valueStyle={{ color: "#8b5cf6" }}
            />
          </Card>
        </Col>
      </Row>

      {/* Stage Distribution */}
      <Row gutter={[16, 16]}>
        <Col span={24}>
          <Card title="Alpha 阶段分布" bordered={false}>
            <Space size="middle">
              {Object.entries(stageCounts || {}).map(([stage, count]) => (
                <Tag key={stage} color={
                  stage === "approved" ? "gold" :
                  stage === "qualified" ? "green" :
                  stage === "testing" ? "blue" :
                  stage === "critique_rejected" ? "red" :
                  "default"
                }>
                  {stage} — {count as number}
                </Tag>
              ))}
            </Space>
          </Card>
        </Col>
      </Row>

      {/* Quick Actions */}
      <Row gutter={[16, 16]}>
        <Col span={24}>
          <Card title="快捷操作" bordered={false}>
            <Space size="middle" wrap>
              <Button icon={<ExperimentOutlined />} onClick={() => window.location.hash = "#/generate"}>
                Alpha 生成
              </Button>
              <Button icon={<RobotOutlined />} onClick={runFullPipeline} loading={pipelineRunning}>
                全链路流水线
              </Button>
              <Button icon={<ClusterOutlined />} onClick={() => window.location.hash = "#/evolution"}>
                进化实验室
              </Button>
              <Button icon={<FundOutlined />} onClick={() => window.location.hash = "#/portfolio"}>
                组合优化
              </Button>
              <Button icon={<MedicineBoxOutlined />} onClick={() => window.location.hash = "#/doctor"}>
                Alpha 医生
              </Button>
              <Button icon={<BranchesOutlined />} onClick={() => window.location.hash = "#/versions"}>
                版本控制
              </Button>
              <Button icon={<DashboardOutlined />} onClick={() => window.location.hash = "#/knowledge"}>
                知识库
              </Button>
            </Space>
          </Card>
        </Col>
      </Row>

      {/* Knowledge Base Stats */}
      {stats?.knowledge_base && (
        <Row gutter={[16, 16]}>
          <Col span={24}>
            <Card title="知识库 & Alpha 记忆" bordered={false}>
              <Row gutter={16}>
                <Col span={6}>
                  <Statistic title="记忆条目" value={stats.knowledge_base.total_memories || 0} />
                </Col>
                <Col span={6}>
                  <Statistic title="学习模式" value={stats.knowledge_base.total_patterns || 0} />
                </Col>
                <Col span={6}>
                  <Statistic title="文档数" value={stats.knowledge_base.documents || 0} />
                </Col>
                <Col span={6}>
                  <Statistic title="成功/失败比" value={`${stats.knowledge_base.outcomes?.success || 0}/${stats.knowledge_base.outcomes?.failure || 0}`} />
                </Col>
              </Row>
            </Card>
          </Col>
        </Row>
      )}
    </Space>
  );
};

export default Dashboard;
