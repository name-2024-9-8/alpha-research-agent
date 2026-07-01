import React, { useState, useEffect } from "react";
import {
  Card, Form, Input, Button, Table, Tag, Space, Typography,
  Alert, Descriptions, Collapse, message, Statistic,
} from "antd";
import {
  ArrowLeftOutlined, MedicineBoxOutlined,
  ReloadOutlined, SaveOutlined,
} from "@ant-design/icons";
import type { ColumnsType } from "antd/es/table";
import {
  diagnoseAlpha, fetchAlphas, runBacktest, commitAlphaVersion,
  type AlphaExpression, type BacktestResult,
  type DiagnoseResult,
} from "../services/api";

const { Title, Text } = Typography;
const { Panel } = Collapse;

const DoctorPage: React.FC = () => {
  const [alphas, setAlphas] = useState<AlphaExpression[]>([]);
  const [selectedAlpha, setSelectedAlpha] = useState<AlphaExpression | null>(null);
  const [backtest, setBacktest] = useState<BacktestResult | null>(null);
  const [diagnosis, setDiagnosis] = useState<DiagnoseResult | null>(null);
  const [loading, setLoading] = useState(false);
  const [saving, setSaving] = useState(false);
  const [diagnosing, setDiagnosing] = useState(false);
  const [error, setError] = useState("");

  useEffect(() => {
    loadAlphas();
  }, []);

  const loadAlphas = async () => {
    setLoading(true);
    try {
      const res = await fetchAlphas({ limit: 100 });
      setAlphas(res.alphas.filter((a) => a.expression));
    } catch (err: any) {
      message.error(err.message || "加载失败");
    } finally {
      setLoading(false);
    }
  };

  const handleDiagnose = async () => {
    if (!selectedAlpha) {
      message.warning("请先选择一个 Alpha");
      return;
    }
    setDiagnosing(true);
    setError("");
    setDiagnosis(null);
    try {
      // Run backtest first to get metrics
      const btRes = await runBacktest(selectedAlpha.id!, {
        expression: selectedAlpha.expression,
        start_date: "2020-01-01",
        end_date: "2024-12-31",
      });
      setBacktest(btRes.result);

      const metrics: Record<string, number> = {
        ic_mean: btRes.result.metrics.ic_mean,
        ic_std: btRes.result.metrics.ic_std,
        ic_ir: btRes.result.metrics.ic_ir,
        sharpe: btRes.result.metrics.sharpe,
        turnover: btRes.result.metrics.turnover,
        fitness: btRes.result.metrics.fitness,
        drawdown: btRes.result.metrics.drawdown,
        win_rate: btRes.result.metrics.win_rate,
      };

      const res = await diagnoseAlpha({
        alpha_id: selectedAlpha.id!,
        expression: selectedAlpha.expression,
        metrics,
      });
      setDiagnosis(res);
      message.success("诊断完成");
    } catch (err: any) {
      const msg = err?.response?.data?.detail || err?.message || "诊断失败";
      setError(typeof msg === "string" ? msg : JSON.stringify(msg));
    } finally {
      setDiagnosing(false);
    }
  };

  const priorityColor = (p: string) => {
    const map: Record<string, string> = {
      critical: "red", high: "orange", medium: "gold", low: "green",
    };
    return map[p] || "default";
  };

  const alphaColumns: ColumnsType<AlphaExpression> = [
    { title: "ID", dataIndex: "id", width: 70, render: (id: string) => <Tag color="blue">{id}</Tag> },
    { title: "Expression", width: 300, ellipsis: true, render: (e: string) => <code style={{ color: "#38bdf8" }}>{e.slice(0, 50)}</code> },
    { title: "Fitness", width: 80, render: (r: AlphaExpression) => r.fitness?.toFixed(3) || "-" },
  ];

  return (
    <Space direction="vertical" style={{ width: "100%" }}>
      <Title level={3} style={{ margin: 0 }}>
        <MedicineBoxOutlined /> Alpha Doctor — Deep Diagnosis
      </Title>

      <Alert
        type="info"
        message="How it works"
        description="Select an Alpha → Run Backtest → Diagnose → Receive Prescription with modified expression"
        style={{ borderRadius: 8 }}
      />

      {/* Step 1: Select Alpha */}
      <Card title="Step 1: Select Alpha" bordered={false}>
        <Table
          columns={alphaColumns}
          dataSource={alphas}
          rowKey={(r) => r.id || r.expression}
          loading={loading}
          pagination={{ pageSize: 10 }}
          size="small"
          onRow={(record) => ({
            style: {
              cursor: "pointer",
              background: selectedAlpha?.id === record.id ? "#1e293b" : "transparent",
            },
            onClick: () => setSelectedAlpha(record),
          })}
        />
        {selectedAlpha && (
          <Alert
            style={{ marginTop: 8 }}
            message={`Selected: ${selectedAlpha.id}`}
            description={<code style={{ color: "#38bdf8" }}>{selectedAlpha.expression}</code>}
            type="success"
            showIcon
            closable
          />
        )}
      </Card>

      {/* Diagnose button */}
      <Card bordered={false}>
        <Button
          type="primary"
          size="large"
          icon={<MedicineBoxOutlined />}
          loading={diagnosing}
          disabled={!selectedAlpha}
          onClick={handleDiagnose}
        >
          Run Diagnosis
        </Button>
      </Card>

      {error && <Alert type="error" message="Error" description={error} closable />}

      {/* Results */}
      {diagnosis && (
        <>
          <Card title="Priority" bordered={false}>
            <Tag color={priorityColor(diagnosis.priority)} style={{ fontSize: 16 }}>
              {diagnosis.priority.toUpperCase()}
            </Tag>
          </Card>

          {diagnosis.issues.length > 0 && (
            <Card title="Issues Found" bordered={false}>
              <ul style={{ margin: 0, paddingLeft: 20 }}>
                {diagnosis.issues.map((issue, i) => (
                  <li key={i} style={{ color: "#fca5a5", marginBottom: 4 }}>{issue}</li>
                ))}
              </ul>
            </Card>
          )}

          {diagnosis.suggestions.length > 0 && (
            <Card title="Suggestions" bordered={false}>
              <ul style={{ margin: 0, paddingLeft: 20 }}>
                {diagnosis.suggestions.map((s, i) => (
                  <li key={i} style={{ color: "#86efac", marginBottom: 4 }}>{s}</li>
                ))}
              </ul>
            </Card>
          )}

          {diagnosis.modified_expression && (
            <Card title="Modified Expression (Prescribed)" bordered={false}>
              <Space direction="vertical" style={{ width: "100%" }}>
                <code style={{
                  background: "#020617",
                  padding: 16,
                  borderRadius: 4,
                  color: "#38bdf8",
                  fontSize: 14,
                  display: "block",
                  wordBreak: "break-all",
                }}>
                  {diagnosis.modified_expression}
                </code>
                <Space>
                  <Button icon={<SaveOutlined />} type="primary" loading={saving} onClick={async () => {
                    if (!selectedAlpha || !diagnosis?.modified_expression) {
                      message.warning("请填写修改后的表达式");
                      return;
                    }
                    setSaving(true);
                    try {
                      await commitAlphaVersion(selectedAlpha.id!, {
                        new_expression: diagnosis.modified_expression,
                        reason: "Applied diagnosis suggestion",
                        market_regime: "sideways",
                      });
                      message.success("已保存为新版本");
                      setSelectedAlpha({ ...selectedAlpha, expression: diagnosis.modified_expression });
                    } catch (err: any) {
                      message.error(err.message || "保存失败");
                    } finally {
                      setSaving(false);
                    }
                  }}>
                    Save Modified Alpha
                  </Button>
                  <Button icon={<ReloadOutlined />} onClick={() => {
                    setSelectedAlpha({ ...selectedAlpha!, expression: diagnosis.modified_expression! });
                    message.info("表达式已更新，请重新运行诊断");
                  }}>
                    Apply & Rediagnose
                  </Button>
                </Space>
              </Space>
            </Card>
          )}

          {/* Backtest metrics */}
          {backtest && (
            <Card title="Backtest Metrics" bordered={false}>
              <Space size="large">
                <Statistic title="IC IR" value={backtest.metrics.ic_ir} precision={4} />
                <Statistic title="Sharpe" value={backtest.metrics.sharpe} precision={4} />
                <Statistic title="Fitness" value={backtest.metrics.fitness} precision={4} />
                <Statistic title="Turnover" value={backtest.metrics.turnover} precision={4} />
                <Statistic title="Win Rate" value={backtest.metrics.win_rate * 100} precision={2} suffix="%" />
              </Space>
            </Card>
          )}
        </>
      )}
    </Space>
  );
};

export default DoctorPage;
