import React, { useState, useEffect } from "react";
import {
  Card, Form, Input, Select, Button, Table, Tag, Space, Typography,
  Alert, Collapse, Steps, message, Row, Col, Statistic,
} from "antd";
import {
  RobotOutlined, ThunderboltOutlined, CheckCircleOutlined,
  PlayCircleOutlined, LoadingOutlined,
} from "@ant-design/icons";
import type { ColumnsType } from "antd/es/table";
import {
  runPipeline, submitToWQB, queryWQBStatus,
  type WQBSubmitResult, type WQBQueryResult,
  type PipelineRequest,
} from "../services/api";

const { Title, Text } = Typography;
const { Panel } = Collapse;

const DATA_SOURCES = [
  { value: "synthetic", label: "Synthetic (Random Walk)" },
  { value: "parquet", label: "Parquet File" },
  { value: "csv", label: "CSV File" },
  { value: "akshare", label: "AKShare (A-shares)" },
  { value: "tushare", label: "Tushare Pro" },
];

const BACKTEST_MODES = [
  { value: "local", label: "Local Only — Fast backtest on OHLCV data" },
  { value: "wqb", label: "WQB Only — Submit all to WorldQuant Brain" },
  {
    value: "hybrid",
    label: "Hybrid — Local filter → WQB precise (Recommended)",
  },
];

const PIPELINE_STEPS = [
  "Market Analysis",
  "Research Hypothesis",
  "Alpha Generation",
  "Backtesting",
  "Critique",
  "Alpha Doctor",
  "Evolution",
  "ML Prediction",
  "Portfolio Opt",
];

const PipelinePage: React.FC = () => {
  const [form] = Form.useForm();
  const [running, setRunning] = useState(false);
  const [progressStep, setProgressStep] = useState(-1);
  const [result, setResult] = useState<any>(null);
  const [error, setError] = useState<string>("");
  const [wqbExpression, setWqbExpression] = useState("");
  const [wqbResult, setWqbResult] = useState<WQBSubmitResult | null>(null);
  const [wqbStatus, setWqbStatus] = useState<WQBQueryResult | null>(null);
  const [wqbLoading, setWqbLoading] = useState(false);
  const [backtestMode, setBacktestMode] = useState<string>("local");

  useEffect(() => {
    const mode = form.getFieldValue("backtest_mode");
    if (mode) setBacktestMode(mode);
  }, [form]);

  const handleRunPipeline = async () => {
    const values = await form.validateFields();
    setRunning(true);
    setProgressStep(0);
    setError("");
    setWqbResult(null);
    setWqbStatus(null);
    setResult(null);
    try {
      const res = await runPipeline(values as PipelineRequest);
      setProgressStep(PIPELINE_STEPS.length);
      setResult(res);
      message.success("Pipeline 完成");
    } catch (e: any) {
      const msg = e?.response?.data?.detail || e?.message || "Pipeline failed";
      setError(typeof msg === "string" ? msg : JSON.stringify(msg));
    } finally {
      setRunning(false);
    }
  };

  const handleSubmitToWQB = async () => {
    if (!wqbExpression.trim()) {
      setError("Please enter an alpha expression.");
      return;
    }
    try {
      const res = await submitToWQB({
        alpha_id: "manual_" + Date.now(),
        expression: wqbExpression,
        universe: "CHINA_TOP500",
        delay: 0,
        neutralization: "Global",
      });
      setWqbResult(res);
      message.success(res.success ? "WQB submission successful" : res.message);
      if (res.submission_id) {
        pollWQB(res.submission_id);
      }
    } catch (e: any) {
      const msg = e?.response?.data?.detail || e?.message || "WQB submission failed";
      setError(typeof msg === "string" ? msg : JSON.stringify(msg));
    }
  };

  const pollWQB = async (submissionId: string) => {
    setWqbLoading(true);
    try {
      for (let i = 0; i < 60; i++) {
        await new Promise((r) => setTimeout(r, 10000));
        const status = await queryWQBStatus(submissionId);
        setWqbStatus(status);
        if (["ready", "failed", "error"].includes(status.status)) break;
      }
    } catch {
      // ignore poll errors
    } finally {
      setWqbLoading(false);
    }
  };

  // Parse pipeline result for display
  const topAlphas = result?.top_alphas || [];
  const pipelineStages = result?.pipeline_stages || result?.stages || [];

  const alphaColumns: ColumnsType<any> = [
    { title: "ID", dataIndex: "id", width: 80, render: (id: string) => <Tag color="blue">{id}</Tag> },
    { title: "Expression", dataIndex: "expression", ellipsis: true, render: (e: string) => <code style={{ color: "#38bdf8" }}>{e.slice(0, 50)}</code> },
    { title: "Fitness", dataIndex: "fitness", width: 90, render: (v: number) => v?.toFixed(4) || "-" },
    { title: "IC IR", dataIndex: "ic_ir", width: 80, render: (v: number) => v?.toFixed(4) || "-" },
    { title: "Sharpe", dataIndex: "sharpe", width: 80, render: (v: number) => v?.toFixed(4) || "-" },
  ];

  return (
    <Space direction="vertical" style={{ width: "100%" }}>
      <Title level={3} style={{ margin: 0 }}>
        <RobotOutlined /> 全链路研究流水线
      </Title>

      <Alert
        type="info"
        message="Pipeline Modes"
        description={
          <Space direction="vertical" size="small">
            <Text><Text strong>Local:</Text> Fast backtest on local OHLCV data (seconds)</Text>
            <Text><Text strong>WQB:</Text> Submit all alphas to WorldQuant Brain for precise metrics (async)</Text>
            <Text><Text strong>Hybrid:</Text> Local filter TOP-50% → WQB precise backtest (recommended)</Text>
          </Space>
        }
        style={{ borderRadius: 8 }}
      />

      {/* ── Pipeline Config ── */}
      <Form form={form} layout="vertical" onValuesChange={(changed) => {
        if ("backtest_mode" in changed) setBacktestMode(changed.backtest_mode);
      }}>
        <Card title="Pipeline Configuration" bordered={false}>
          <Row gutter={16}>
            <Col span={12}>
              <Form.Item label="Hypothesis" name="hypothesis">
                <Input placeholder="e.g., Volume anomaly predicts short-term reversal" />
              </Form.Item>
              <Form.Item label="Backtest Mode" name="backtest_mode">
                <Select options={BACKTEST_MODES} />
              </Form.Item>
              <Form.Item label="Data Source" name="data_source">
                <Select options={DATA_SOURCES} />
              </Form.Item>
              <Form.Item label="Max Alpha Count" name="max_count" initialValue={10}>
                <Input type="number" min={1} max={100} />
              </Form.Item>
            </Col>
            <Col span={12}>
              <Form.Item label="Region" name="region" initialValue="USA">
                <Select options={[
                  { value: "USA", label: "USA" },
                  { value: "China", label: "China" },
                  { value: "Japan", label: "Japan" },
                ]} />
              </Form.Item>
              <Form.Item label="Universe" name="universe" initialValue="USA_3000">
                <Select options={[
                  { value: "USA_3000", label: "USA 3000" },
                  { value: "CHINA_TOP500", label: "CHINA TOP500" },
                  { value: "CHINA_5000", label: "CHINA 5000" },
                ]} />
              </Form.Item>
              <Form.Item label="Min IC-IR Threshold" name="min_ic_ir_threshold" initialValue={0.03}>
                <Input type="number" step={0.01} />
              </Form.Item>
            </Col>
          </Row>

          <Form.Item label="Options" valuePropName="checked" style={{ marginBottom: 0 }}>
            <Space size="large">
              <Form.Item name="do_critic" valuePropName="checked" noStyle>
                <Space><CheckCircleOutlined /> Critique</Space>
              </Form.Item>
              <Form.Item name="do_evolve" valuePropName="checked" noStyle>
                <Space><ThunderboltOutlined /> Evolution</Space>
              </Form.Item>
              <Form.Item name="do_predict" valuePropName="checked" noStyle>
                <Space><CheckCircleOutlined /> ML Prediction</Space>
              </Form.Item>
            </Space>
          </Form.Item>

          {/* WQB Config — shown when hybrid or wqb mode */}
          {(backtestMode === "wqb" || backtestMode === "hybrid") && (
            <Card style={{ marginTop: 16, background: "#020617" }}>
              <Title level={5}><ThunderboltOutlined /> WQB Configuration</Title>
              <Row gutter={16}>
                <Col span={8}>
                  <Form.Item label="WQB Universe" name="wqb_universe" initialValue="CHINA_TOP500">
                    <Input />
                  </Form.Item>
                </Col>
                <Col span={8}>
                  <Form.Item label="WQB Delay" name="wqb_delay" initialValue={0}>
                    <Input type="number" />
                  </Form.Item>
                </Col>
                <Col span={8}>
                  <Form.Item label="WQB Neutralization" name="wqb_neutralization" initialValue="Global">
                    <Select options={[
                      { value: "Global", label: "Global" },
                      { value: "Industry", label: "Industry" },
                      { value: "Quantile", label: "Quantile" },
                    ]} />
                  </Form.Item>
                </Col>
              </Row>
            </Card>
          )}

          <Form.Item style={{ marginTop: 16 }}>
            <Space>
              <Button
                type="primary"
                size="large"
                icon={running ? <LoadingOutlined /> : <PlayCircleOutlined />}
                loading={running}
                onClick={handleRunPipeline}
              >
                {backtestMode === "local" ? "Run Local Pipeline" :
                 backtestMode === "hybrid" ? "Run Hybrid Pipeline" :
                 "Submit to WQB Pipeline"}
              </Button>
            </Space>
          </Form.Item>
        </Card>
      </Form>

      {/* ── Progress ── */}
      {running && (
        <Card title="Pipeline Progress" bordered={false}>
          <Steps
            current={progressStep >= 0 ? progressStep : 0}
            items={PIPELINE_STEPS.map((s) => ({ title: s }))}
          />
        </Card>
      )}

      {/* ── Errors ── */}
      {error && <Alert type="error" message="Error" description={error} closable onClose={() => setError("")} />}

      {/* ── Pipeline Result ── */}
      {result && !running && (
        <>
          <Row gutter={16}>
            <Col span={6}>
              <Card bordered={false}>
                <Statistic title="Generated" value={result.alphas_generated ?? topAlphas.length} />
              </Card>
            </Col>
            <Col span={6}>
              <Card bordered={false}>
                <Statistic title="Backtested" value={result.alphas_backtested ?? topAlphas.length} />
              </Card>
            </Col>
            <Col span={6}>
              <Card bordered={false}>
                <Statistic title="Scored" value={result.alphas_scored ?? 0} />
              </Card>
            </Col>
            <Col span={6}>
              <Card bordered={false}>
                <Statistic title="Approved" value={result.alphas_approved ?? 0} />
              </Card>
            </Col>
          </Row>

          {topAlphas.length > 0 && (
            <Card title="Top Alphas" bordered={false}>
              <Table
                columns={alphaColumns}
                dataSource={topAlphas}
                rowKey={(r) => r.id || r.expression}
                pagination={{ pageSize: 10 }}
                scroll={{ x: 800 }}
              />
            </Card>
          )}
        </>
      )}

      {/* ── Standalone WQB Submit ── */}
      <Collapse style={{ marginTop: 16 }}>
        <Panel header="Submit Individual Alpha to WQB" key="wqb-manual">
          <Form layout="vertical">
            <Form.Item label="Alpha Expression">
              <Input.TextArea
                rows={3}
                placeholder="e.g., (-1 * rank(ts_arg_max(return * scale(close, 20), 5)))"
                value={wqbExpression}
                onChange={(e) => setWqbExpression(e.target.value)}
              />
            </Form.Item>
            <Space>
              <Button type="primary" onClick={handleSubmitToWQB}>
                Submit to WQB
              </Button>
            </Space>
          </Form>
          {wqbResult && (
            <Card size="small" title="Submission Result" style={{ marginTop: 16 }}>
              <pre style={{ whiteSpace: "pre-wrap", color: wqbResult.success ? "#22c55e" : "#ef4444" }}>
                {JSON.stringify(wqbResult, null, 2)}
              </pre>
            </Card>
          )}
          {wqbStatus && (
            <Card size="small" title="WQB Query Status" loading={wqbLoading} style={{ marginTop: 8 }}>
              <pre style={{ whiteSpace: "pre-wrap", color: wqbStatus.status === "ready" ? "#22c55e" : "#e2e8f0" }}>
                {JSON.stringify(wqbStatus, null, 2)}
              </pre>
            </Card>
          )}
        </Panel>
      </Collapse>
    </Space>
  );
};

export default PipelinePage;
