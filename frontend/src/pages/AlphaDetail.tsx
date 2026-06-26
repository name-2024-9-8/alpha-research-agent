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
} from "antd";
import {
  ArrowLeftOutlined,
  ThunderboltOutlined,
  BarChartOutlined,
  ClusterOutlined,
} from "@ant-design/icons";
import { LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer } from "recharts";
import {
  fetchAlphas,
  runBacktest,
  scoreAlpha,
  type AlphaExpression,
  type BacktestResult,
  type AlphaQualityScore,
} from "../services/api";

interface Props {
  alphaId?: string;
  onBack: () => void;
}

const AlphaDetail: React.FC<Props> = ({ alphaId, onBack }) => {
  const [alpha, setAlpha] = useState<AlphaExpression | null>(null);
  const [backtest, setBacktest] = useState<BacktestResult | null>(null);
  const [score, setScore] = useState<AlphaQualityScore | null>(null);
  const [loading, setLoading] = useState(false);
  const [backtestLoading, setBacktestLoading] = useState(false);
  const [scoreLoading, setScoreLoading] = useState(false);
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
      const res = await fetchAlphas({ limit: 100 });
      const found = res.alphas.find((a) => a.id === alphaId);
      if (found) {
        setAlpha(found);
      } else {
        message.error(`未找到 Alpha: ${alphaId}`);
        onBack();
      }
    } catch (err: any) {
      message.error(err.message);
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

      // Convert series to chart data
      if (res.result.ic_series) {
        setIcChartData(
          res.result.ic_series.dates.map((d: string, i: number) => ({
            date: d,
            ic: res.result.ic_series!.values[i],
          }))
        );
      }
      if (res.result.returns_series) {
        setReturnsChartData(
          res.result.returns_series.dates.map((d: string, i: number) => ({
            date: d,
            return: res.result.returns_series!.values[i],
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
      setScore(result);
      message.success("评分完成");
    } catch (err: any) {
      message.error(err.message || "评分失败");
    } finally {
      setScoreLoading(false);
    }
  };

  if (loading) return <p>加载中...</p>;
  if (!alpha) return null;

  const m = backtest?.metrics;

  return (
    <Space direction="vertical" size="large" style={{ width: "100%" }}>
      <Button
        type="text"
        icon={<ArrowLeftOutlined />}
        onClick={onBack}
        style={{ color: "#94a3b8" }}
      >
        返回列表
      </Button>

      {/* Alpha Info */}
      <Card title="Alpha 信息" bordered={false}>
        <Descriptions bordered column={2} size="small">
          <Descriptions.Item label="ID">{alpha.id}</Descriptions.Item>
          <Descriptions.Item label="阶段">
            <Tag color={alpha.stage === "qualified" ? "gold" : "default"}>{alpha.stage}</Tag>
          </Descriptions.Item>
          <Descriptions.Item label="区域">
            <Tag>{alpha.region}</Tag>
          </Descriptions.Item>
          <Descriptions.Item label="股票池">{alpha.universe}</Descriptions.Item>
          <Descriptions.Item label="表达式" span={2}>
            <code style={{ color: "#38bdf8", fontSize: 14 }}>{alpha.expression}</code>
          </Descriptions.Item>
          {alpha.hypothesis && (
            <Descriptions.Item label="假设" span={2}>{alpha.hypothesis}</Descriptions.Item>
          )}
          {alpha.logic_explanation && (
            <Descriptions.Item label="逻辑解释" span={2}>{alpha.logic_explanation}</Descriptions.Item>
          )}
        </Descriptions>
      </Card>

      {/* Metrics */}
      {m ? (
        <Card title="回测指标" bordered={false}>
          <Row gutter={16}>
            <Col span={4}>
              <Statistic title="IC Mean" value={m.ic_mean} precision={4} valueStyle={{ fontSize: 16 }} />
            </Col>
            <Col span={4}>
              <Statistic title="IC IR" value={m.ic_ir} precision={4} valueStyle={{ fontSize: 16 }} />
            </Col>
            <Col span={4}>
              <Statistic title="Rank IC IR" value={m.rank_ic_ir} precision={4} valueStyle={{ fontSize: 16 }} />
            </Col>
            <Col span={4}>
              <Statistic title="Sharpe" value={m.sharpe} precision={4} valueStyle={{ fontSize: 16 }} />
            </Col>
            <Col span={4}>
              <Statistic title="Turnover" value={m.turnover} precision={4} valueStyle={{ fontSize: 16 }} />
            </Col>
            <Col span={4}>
              <Statistic title="Win Rate" value={m.win_rate * 100} precision={2} suffix="%" valueStyle={{ fontSize: 16 }} />
            </Col>
            <Col span={4}>
              <Statistic title="Max DD" value={m.drawdown} precision={4} valueStyle={{ fontSize: 16 }} />
            </Col>
            <Col span={4}>
              <Statistic title="Fitness" value={m.fitness} precision={4} valueStyle={{ fontSize: 16 }} />
            </Col>
            <Col span={4}>
              <Statistic title="OS Fitness" value={m.os_fitness} precision={4} valueStyle={{ fontSize: 16 }} />
            </Col>
          </Row>

          {(m.train_ic_ir !== undefined || m.test_ic_ir !== undefined) && (
            <Alert
              style={{ marginTop: 16 }}
              message={m.train_ic_ir !== undefined && m.test_ic_ir !== undefined && m.test_ic_ir > 0 && m.train_ic_ir > m.test_ic_ir * 2 ? "警告: 可能过拟合" : "训练/测试 IC IR 正常"}
              type={m.train_ic_ir !== undefined && m.test_ic_ir !== undefined && m.test_ic_ir > 0 && m.train_ic_ir > m.test_ic_ir * 2 ? "error" : "success"}
              showIcon
            />
          )}
        </Card>
      ) : (
        <Alert message="尚未运行回测" description="点击按钮运行回测以查看指标" type="info" showIcon />
      )}

      {/* Charts */}
      {(icChartData.length > 0 || returnsChartData.length > 0) && (
        <Row gutter={16}>
          {icChartData.length > 0 && (
            <Col span={12}>
              <Card title="IC 时序" bordered={false}>
                <ResponsiveContainer width="100%" height={250}>
                  <LineChart data={icChartData}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#334155" />
                    <XAxis dataKey="date" tick={{ fill: "#94a3b8", fontSize: 11 }} />
                    <YAxis tick={{ fill: "#94a3b8", fontSize: 11 }} />
                    <Tooltip
                      contentStyle={{ background: "#1e293b", border: "1px solid #334155" }}
                    />
                    <Line type="monotone" dataKey="ic" stroke="#3b82f6" dot={false} />
                  </LineChart>
                </ResponsiveContainer>
              </Card>
            </Col>
          )}
          {returnsChartData.length > 0 && (
            <Col span={12}>
              <Card title="累计收益" bordered={false}>
                <ResponsiveContainer width="100%" height={250}>
                  <LineChart data={returnsChartData}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#334155" />
                    <XAxis dataKey="date" tick={{ fill: "#94a3b8", fontSize: 11 }} />
                    <YAxis tick={{ fill: "#94a3b8", fontSize: 11 }} />
                    <Tooltip
                      contentStyle={{ background: "#1e293b", border: "1px solid #334155" }}
                    />
                    <Line type="monotone" dataKey="return" stroke="#22c55e" dot={false} />
                  </LineChart>
                </ResponsiveContainer>
              </Card>
            </Col>
          )}
        </Row>
      )}

      {/* Score */}
      {score && (
        <Card title="质量评分" bordered={false}>
          <Row gutter={16}>
            <Col span={6}>
              <Statistic
                title="总分"
                value={score.overall}
                precision={1}
                suffix="/ 100"
                valueStyle={{ color: score.grade === "A" ? "#22c55e" : score.grade === "B" ? "#3b82f6" : "#f59e0b" }}
              />
            </Col>
            <Col span={4}>
              <Statistic title="评级" value={score.grade} valueStyle={{ fontSize: 28, fontWeight: 700 }} />
            </Col>
            <Col span={4}>
              <Statistic title="IC 稳定性" value={score.ic_stability} precision={1} />
            </Col>
            <Col span={4}>
              <Statistic title="Sharpe" value={score.sharpe} precision={1} />
            </Col>
            <Col span={4}>
              <Statistic title="低相关性" value={score.low_correlation} precision={1} />
            </Col>
          </Row>
          {score.feedback.length > 0 && (
            <>
              <Divider />
              <div>
              {score.feedback.map((f, i) => (
                <Tag key={i} style={{ margin: 4 }}>{f}</Tag>
              ))}
              </div>
            </>
          )}
        </Card>
      )}

      {/* Actions */}
      <Card bordered={false}>
        <Space>
          <Button
            type="primary"
            icon={<ThunderboltOutlined />}
            loading={backtestLoading}
            onClick={handleBacktest}
          >
            运行回测
          </Button>
          <Button
            icon={<BarChartOutlined />}
            loading={scoreLoading}
            disabled={!backtest}
            onClick={handleScore}
          >
            质量评分
          </Button>
          <Button icon={<ClusterOutlined />} disabled>
            进化优化
          </Button>
        </Space>
      </Card>
    </Space>
  );
};

export default AlphaDetail;
