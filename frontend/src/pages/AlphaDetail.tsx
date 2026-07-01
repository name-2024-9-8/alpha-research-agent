import React, { useEffect, useState } from "react";
import {
  Card,
  Descriptions,
  Tag,
  Button,
  Space,
  Row,
  Col,
  Statistic,
  message,
  Divider,
  Alert,
  Modal,
  Tabs,
} from "antd";
import {
  ArrowLeftOutlined,
  BarChartOutlined,
  ClusterOutlined,
  ExperimentOutlined,
  SafetyOutlined,
  ThunderboltOutlined,
  BranchesOutlined,
  CheckCircleOutlined,
  CloseCircleOutlined,
} from "@ant-design/icons";
import { LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer } from "recharts";
import {
  fetchAlphaDetail,
  runBacktest,
  scoreAlpha,
  critiqueAlpha,
  predictAlphaQuality,
  embedAlpha,
  fetchAlphaVersions,
  commitAlphaVersion,
  type AlphaExpression,
  type BacktestResult,
  type AlphaQualityScore,
  type CritiqueResult,
  type MLPrediction,
} from "../services/api";

interface Props {
  alphaId?: string;
  onBack: () => void;
}

const AlphaDetail: React.FC<Props> = ({ alphaId, onBack }) => {
  const [alpha, setAlpha] = useState<AlphaExpression | null>(null);
  const [backtest, setBacktest] = useState<BacktestResult | null>(null);
  const [score, setScore] = useState<AlphaQualityScore | null>(null);
  const [critique, setCritique] = useState<CritiqueResult | null>(null);
  const [prediction, setPrediction] = useState<MLPrediction | null>(null);
  const [versionHistory, setVersionHistory] = useState<any[]>([]);
  const [loading, setLoading] = useState(false);
  const [backtestLoading, setBacktestLoading] = useState(false);
  const [scoreLoading, setScoreLoading] = useState(false);
  const [critiqueLoading, setCritiqueLoading] = useState(false);
  const [predictLoading, setPredictLoading] = useState(false);
  const [embedLoading, setEmbedLoading] = useState(false);
  const [versionLoading, setVersionLoading] = useState(false);
  const [commitVisible, setCommitVisible] = useState(false);
  const [newExpression, setNewExpression] = useState("");
  const [commitReason, setCommitReason] = useState("");
  const [icChartData, setIcChartData] = useState<any[]>([]);
  const [returnsChartData, setReturnsChartData] = useState<any[]>([]);

  useEffect(() => {
    if (!alphaId) {
      message.warning("缺少 Alpha ID");
      return;
    }
    loadAlpha();
  }, [alphaId]);

  const loadAlpha = async () => {
    setLoading(true);
    try {
      const res = await fetchAlphaDetail(alphaId!);
      setAlpha(res);
    } catch (err: any) {
      message.error(`加载 Alpha 失败: ${err.message}`);
      onBack();
    } finally {
      setLoading(false);
    }
  };

  const handleBacktest = async () => {
    if (!alpha) return;
    setBacktestLoading(true);
    try {
      const res = await runBacktest(alpha.id!, {
        expression: alpha.expression,
        start_date: "2020-01-01",
        end_date: "2024-12-31",
      });
      setBacktest(res.result);

      if (res.result.ic_series) {
        setIcChartData(
          res.result.ic_series.dates.map((d: string, i: number) => ({
            date: d, ic: res.result.ic_series!.values[i],
          }))
        );
      }
      if (res.result.returns_series) {
        setReturnsChartData(
          res.result.returns_series.dates.map((d: string, i: number) => ({
            date: d, return: res.result.returns_series!.values[i],
          }))
        );
      }

      message.success("回测完成");
    } catch (err: any) {
      message.error(err.message || "回测失败");
    } finally {
      setBacktestLoading(false);
    }
  };

  const handleScore = async () => {
    if (!alpha || !backtest) {
      message.warning("请先运行回测");
      return;
    }
    setScoreLoading(true);
    try {
      const result = await scoreAlpha({
        alpha_id: alpha.id!,
        expression: alpha.expression,
        backtest_metrics: {
          ic_mean: backtest.metrics.ic_mean,
          ic_std: backtest.metrics.ic_std,
          ic_ir: backtest.metrics.ic_ir,
          sharpe: backtest.metrics.sharpe,
          turnover: backtest.metrics.turnover,
          fitness: backtest.metrics.fitness,
        },
      });
      setScore(result.score);
      message.success("评分完成");
    } catch (err: any) {
      message.error(err.message || "评分失败");
    } finally {
      setScoreLoading(false);
    }
  };

  const handleCritique = async () => {
    if (!alpha || !backtest) {
      message.warning("请先运行回测");
      return;
    }
    setCritiqueLoading(true);
    try {
      const res = await critiqueAlpha(alpha.id!, {
        alpha_id: alpha.id!,
        expression: alpha.expression,
        backtest_metrics: {
          ic_mean: backtest.metrics.ic_mean,
          ic_std: backtest.metrics.ic_std,
          ic_ir: backtest.metrics.ic_ir,
          sharpe: backtest.metrics.sharpe,
          turnover: backtest.metrics.turnover,
          fitness: backtest.metrics.fitness,
          rank_ic_ir: backtest.metrics.rank_ic_ir,
          train_ic_ir: backtest.metrics.train_ic_ir || 0,
          test_ic_ir: backtest.metrics.test_ic_ir || 0,
          mc_p_value: backtest.metrics.mc_p_value || 0,
          drawdown: backtest.metrics.drawdown,
          volatility: backtest.metrics.volatility,
        },
      });
      setCritique(res.result);
      message.success("审查完成");
    } catch (err: any) {
      message.error(err.message || "审查失败");
    } finally {
      setCritiqueLoading(false);
    }
  };

  const handlePredict = async () => {
    if (!alpha || !backtest) {
      message.warning("请先运行回测");
      return;
    }
    setPredictLoading(true);
    try {
      const res = await predictAlphaQuality(alpha.id!, alpha.expression, {
        ic_mean: backtest.metrics.ic_mean,
        ic_ir: backtest.metrics.ic_ir,
        sharpe: backtest.metrics.sharpe,
        turnover: backtest.metrics.turnover,
        fitness: backtest.metrics.fitness,
      });
      setPrediction(res);
      message.success("预测完成");
    } catch (err: any) {
      message.error(err.message || "预测失败");
    } finally {
      setPredictLoading(false);
    }
  };

  const handleEmbed = async () => {
    if (!alpha) return;
    setEmbedLoading(true);
    try {
      await embedAlpha(alpha.id!, alpha.expression);
      message.success("Embedding 生成完成");
    } catch (err: any) {
      message.error(err.message || "Embedding 失败");
    } finally {
      setEmbedLoading(false);
    }
  };

  const handleLoadVersions = async () => {
    if (!alphaId) return;
    setVersionLoading(true);
    try {
      const res = await fetchAlphaVersions(alphaId);
      setVersionHistory(res.versions || []);
    } catch (err: any) {
      message.error(err.message);
    } finally {
      setVersionLoading(false);
    }
  };

  const handleCommit = async () => {
    if (!alpha || !newExpression.trim()) {
      message.warning("请填写新表达式");
      return;
    }
    try {
      await commitAlphaVersion(alpha.id!, {
        new_expression: newExpression,
        reason: commitReason || "Manual revision",
        market_regime: "sideways",
      });
      message.success("版本已提交");
      setCommitVisible(false);
      setNewExpression("");
      setCommitReason("");
      handleLoadVersions();
    } catch (err: any) {
      message.error(err.message || "提交失败");
    }
  };

  const m = backtest?.metrics;

  const verdictColor = (v: string) => {
    const map: Record<string, string> = {
      approve: "green", conditional_approve: "gold", revise: "orange", reject: "red",
    };
    return map[v] || "default";
  };

  const tabs = [
    {
      key: "metrics",
      label: (<><BarChartOutlined /> 回测指标</>),
      children: m ? (
        <>
          <Row gutter={16}>
            {[
              { title: "IC Mean", value: m.ic_mean, prec: 4 },
              { title: "IC IR", value: m.ic_ir, prec: 4 },
              { title: "Rank IC IR", value: m.rank_ic_ir, prec: 4 },
              { title: "Sharpe", value: m.sharpe, prec: 4 },
              { title: "Turnover", value: m.turnover, prec: 4 },
              { title: "Win Rate", value: m.win_rate * 100, prec: 2, suffix: "%" },
              { title: "Max DD", value: m.drawdown, prec: 4 },
              { title: "Fitness", value: m.fitness, prec: 4 },
              { title: "OS Fitness", value: m.os_fitness, prec: 4 },
            ].map((s) => (
              <Col span={3} key={s.title}>
                <Statistic title={s.title} value={s.value} precision={s.prec} suffix={s.suffix || ""} valueStyle={{ fontSize: 15 }} />
              </Col>
            ))}
          </Row>
          {(m.train_ic_ir !== undefined || m.test_ic_ir !== undefined) && (
            <Alert
              style={{ marginTop: 16 }}
              message={
                m.train_ic_ir !== undefined && m.test_ic_ir !== undefined && m.test_ic_ir > 0 && m.train_ic_ir > m.test_ic_ir * 2
                  ? "Warning: Possible overfitting"
                  : "Train/Test IC IR normal"
              }
              type={
                m.train_ic_ir !== undefined && m.test_ic_ir !== undefined && m.test_ic_ir > 0 && m.train_ic_ir > m.test_ic_ir * 2
                  ? "error" : "success"
              }
              showIcon
            />
          )}
        </>
      ) : (
        <Alert message="No backtest yet" description="Click 'Run Backtest' to see metrics" type="info" showIcon />
      ),
    },
    {
      key: "charts",
      label: (<><ClusterOutlined /> 图表</>),
      children: (icChartData.length > 0 || returnsChartData.length > 0) ? (
        <Row gutter={16}>
          {icChartData.length > 0 && (
            <Col span={12}>
              <Card title="IC Time Series" bordered={false}>
                <ResponsiveContainer width="100%" height={250}>
                  <LineChart data={icChartData}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#334155" />
                    <XAxis dataKey="date" tick={{ fill: "#94a3b8", fontSize: 11 }} />
                    <YAxis tick={{ fill: "#94a3b8", fontSize: 11 }} />
                    <Tooltip contentStyle={{ background: "#1e293b", border: "1px solid #334155" }} />
                    <Line type="monotone" dataKey="ic" stroke="#3b82f6" dot={false} />
                  </LineChart>
                </ResponsiveContainer>
              </Card>
            </Col>
          )}
          {returnsChartData.length > 0 && (
            <Col span={12}>
              <Card title="Returns" bordered={false}>
                <ResponsiveContainer width="100%" height={250}>
                  <LineChart data={returnsChartData}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#334155" />
                    <XAxis dataKey="date" tick={{ fill: "#94a3b8", fontSize: 11 }} />
                    <YAxis tick={{ fill: "#94a3b8", fontSize: 11 }} />
                    <Tooltip contentStyle={{ background: "#1e293b", border: "1px solid #334155" }} />
                    <Line type="monotone" dataKey="return" stroke="#22c55e" dot={false} />
                  </LineChart>
                </ResponsiveContainer>
              </Card>
            </Col>
          )}
        </Row>
      ) : (
        <Alert message="No chart data" description="Run backtest first" type="info" showIcon />
      ),
    },
    {
      key: "score",
      label: (<><SafetyOutlined /> 质量评分</>),
      children: score ? (
        <>
          <Row gutter={16}>
            <Col span={6}>
              <Statistic title="Overall" value={score.overall} precision={1} suffix="/ 100"
                valueStyle={{ color: score.grade === "A" ? "#22c55e" : score.grade === "B" ? "#3b82f6" : "#f59e0b" }} />
            </Col>
            <Col span={4}><Statistic title="Grade" value={score.grade} valueStyle={{ fontSize: 28, fontWeight: 700 }} /></Col>
            <Col span={4}><Statistic title="IC Stability" value={score.ic_stability} precision={1} /></Col>
            <Col span={4}><Statistic title="Sharpe" value={score.sharpe} precision={1} /></Col>
            <Col span={4}><Statistic title="Low Correlation" value={score.low_correlation} precision={1} /></Col>
          </Row>
          {score.feedback.length > 0 && (
            <Space wrap style={{ marginTop: 16 }}>
              {score.feedback.map((f, i) => <Tag key={i}>{f}</Tag>)}
            </Space>
          )}
        </>
      ) : (
        <Alert message="No score yet" description="Run backtest then click 'Score'" type="info" showIcon />
      ),
    },
    {
      key: "critique",
      label: (<><ExperimentOutlined /> 审查</>),
      children: critique ? (
        <>
          <Alert
            message={<Tag color={verdictColor(critique.verdict)}>{critique.verdict.toUpperCase()}</Tag>}
            description={<p style={{ margin: 0 }}>{critique.summary}</p>}
            type={critique.verdict === "approve" ? "success" : critique.verdict === "reject" ? "error" : "warning"}
            showIcon
          />
          <Divider />
          {critique.dimensions.map((d) => (
            <Card key={d.dimension} size="small" style={{ marginBottom: 8 }}>
              <Descriptions column={1} size="small">
                <Descriptions.Item label="Dimension">{d.dimension}</Descriptions.Item>
                <Descriptions.Item label="Score">
                  <Tag color={d.score >= 70 ? "green" : d.score >= 40 ? "orange" : "red"}>{d.score.toFixed(1)}</Tag>
                </Descriptions.Item>
                <Descriptions.Item label="Verdict">
                  <Tag color={d.verdict === "pass" ? "green" : d.verdict === "fail" ? "red" : "orange"}>{d.verdict}</Tag>
                </Descriptions.Item>
                {d.detail && <Descriptions.Item label="Detail">{d.detail}</Descriptions.Item>}
              </Descriptions>
            </Card>
          ))}
        </>
      ) : (
        <Alert message="No critique yet" description="Run backtest then click 'Critique'" type="info" showIcon />
      ),
    },
    {
      key: "prediction",
      label: (<><ThunderboltOutlined /> ML 预测</>),
      children: prediction ? (
        <Row gutter={16}>
          <Col span={6}><Statistic title="Pred IC IR" value={prediction.predicted_ic_ir} precision={4} /></Col>
          <Col span={6}><Statistic title="Pred Sharpe" value={prediction.predicted_sharpe} precision={4} /></Col>
          <Col span={6}><Statistic title="Pred Lifespan" value={prediction.predicted_lifespan_days} suffix=" days" /></Col>
          <Col span={6}><Statistic title="Success Prob" value={prediction.success_probability * 100} precision={1} suffix="%" /></Col>
        </Row>
      ) : (
        <Alert message="No prediction yet" description="Run backtest then click 'Predict'" type="info" showIcon />
      ),
    },
    {
      key: "versions",
      label: (<><BranchesOutlined /> 版本</>),
      children: (
        <>
          <Button type="primary" icon={<BranchesOutlined />} onClick={() => setCommitVisible(true)}>
            New Commit
          </Button>
          <Divider />
          {versionHistory.length === 0 ? (
            <p style={{ color: "#94a3b8", textAlign: "center", padding: 20 }}>No version history</p>
          ) : (
            <Space direction="vertical" style={{ width: "100%" }}>
              {versionHistory.map((v: any) => (
                <Card key={v.version} size="small" style={{ marginBottom: 4 }}>
                  <Descriptions column={2} size="small">
                    <Descriptions.Item label={`v${v.version}`}>{v.expression?.slice(0, 50)}</Descriptions.Item>
                    <Descriptions.Item label="Action"><Tag>{v.action}</Tag></Descriptions.Item>
                    <Descriptions.Item label="Reason">{v.reason}</Descriptions.Item>
                    <Descriptions.Item label="Date">{new Date(v.committed_at).toLocaleString()}</Descriptions.Item>
                  </Descriptions>
                </Card>
              ))}
            </Space>
          )}
        </>
      ),
    },
  ];

  if (loading) return <p>Loading...</p>;
  if (!alpha) return null;

  return (
    <Space direction="vertical" size="large" style={{ width: "100%" }}>
      <Button type="text" icon={<ArrowLeftOutlined />} onClick={onBack} style={{ color: "#94a3b8" }}>
        Back to list
      </Button>

      {/* Alpha Info */}
      <Card title="Alpha Info" bordered={false}>
        <Descriptions bordered column={2} size="small">
          <Descriptions.Item label="ID"><Tag color="blue">{alpha.id}</Tag></Descriptions.Item>
          <Descriptions.Item label="Stage">
            <Tag color={alpha.stage === "qualified" ? "gold" : "default"}>{alpha.stage}</Tag>
          </Descriptions.Item>
          <Descriptions.Item label="Region"><Tag>{alpha.region}</Tag></Descriptions.Item>
          <Descriptions.Item label="Universe">{alpha.universe}</Descriptions.Item>
          <Descriptions.Item label="Expression" span={2}>
            <code style={{ color: "#38bdf8", fontSize: 14 }}>{alpha.expression}</code>
          </Descriptions.Item>
          {alpha.hypothesis && <Descriptions.Item label="Hypothesis" span={2}>{alpha.hypothesis}</Descriptions.Item>}
          {alpha.logic_explanation && <Descriptions.Item label="Logic" span={2}>{alpha.logic_explanation}</Descriptions.Item>}
        </Descriptions>
      </Card>

      {/* Actions */}
      <Card bordered={false}>
        <Space>
          <Button type="primary" icon={<ThunderboltOutlined />} loading={backtestLoading} onClick={handleBacktest}>
            Backtest
          </Button>
          <Button icon={<BarChartOutlined />} loading={scoreLoading} disabled={!backtest} onClick={handleScore}>
            Score
          </Button>
          <Button icon={<ExperimentOutlined />} loading={critiqueLoading} disabled={!backtest} onClick={handleCritique}>
            Critique
          </Button>
          <Button icon={<ExperimentOutlined />} loading={predictLoading} disabled={!backtest} onClick={handlePredict}>
            Predict
          </Button>
          <Button icon={<ClusterOutlined />} loading={embedLoading} onClick={handleEmbed}>
            Embed
          </Button>
          <Button icon={<BranchesOutlined />} loading={versionLoading} onClick={handleLoadVersions}>
            Load Versions
          </Button>
        </Space>
      </Card>

      {/* Detail Tabs */}
      <Card size="small">
        <Tabs defaultActiveKey="metrics" items={tabs} />
      </Card>

      {/* Commit Modal */}
      <Modal
        title="Commit New Version"
        open={commitVisible}
        onOk={handleCommit}
        onCancel={() => setCommitVisible(false)}
        okText="Commit"
      >
        <Space direction="vertical" style={{ width: "100%" }}>
          <Descriptions title="Current" bordered size="small" column={1}>
            <Descriptions.Item label="Expression">{alpha.expression}</Descriptions.Item>
          </Descriptions>
          <label style={{ marginBottom: 4, display: "block" }}>New Expression</label>
          <textarea
            rows={4}
            style={{ width: "100%", padding: 8, background: "#020617", color: "#e2e8f0", border: "1px solid #334155", borderRadius: 4, fontFamily: "monospace" }}
            value={newExpression}
            onChange={(e) => setNewExpression(e.target.value)}
          />
          <label style={{ marginBottom: 4, display: "block" }}>Reason</label>
          <input
            style={{ width: "100%", padding: 8, background: "#020617", color: "#e2e8f0", border: "1px solid #334155", borderRadius: 4 }}
            value={commitReason}
            onChange={(e) => setCommitReason(e.target.value)}
            placeholder="e.g., Increased window from 5 to 10"
          />
        </Space>
      </Modal>
    </Space>
  );
};

export default AlphaDetail;
