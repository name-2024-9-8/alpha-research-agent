import React, { useState, useEffect } from "react";
import {
  Card, Table, Tag, Button, Space, Typography, message, Descriptions,
  Modal, Input, Alert, Statistic, Row, Col, Form,
} from "antd";
import {
  BranchesOutlined, RollbackOutlined, HistoryOutlined,
  ThunderboltOutlined,
} from "@ant-design/icons";
import type { ColumnsType } from "antd/es/table";
import {
  listAllVersions, commitAlphaVersion, rollbackAlphaVersion,
  fetchAlphaVersions, type AlphaVersion,
} from "../services/api";

const { Title } = Typography;
const { TextArea } = Input;

interface VersionSummary {
  alpha_id: string;
  total_versions: number;
  latest_version: number;
  latest_expression: string;
}

const VersionsPage: React.FC = () => {
  const [summaries, setSummaries] = useState<VersionSummary[]>([]);
  const [loading, setLoading] = useState(true);
  const [selectedAlphaId, setSelectedAlphaId] = useState<string | null>(null);
  const [versionHistory, setVersionHistory] = useState<AlphaVersion[]>([]);
  const [historyLoading, setHistoryLoading] = useState(false);
  const [commitVisible, setCommitVisible] = useState(false);
  const [rollbackVisible, setRollbackVisible] = useState(false);
  const [committing, setCommitting] = useState(false);
  const [rollingBack, setRollingBack] = useState(false);
  const [newExpression, setNewExpression] = useState("");
  const [commitReason, setCommitReason] = useState("");
  const [rollbackTarget, setRollbackTarget] = useState<number>(0);

  useEffect(() => {
    loadSummaries();
  }, []);

  const loadSummaries = async () => {
    setLoading(true);
    try {
      const res = await listAllVersions();
      setSummaries(res.versions || []);
    } catch (err: any) {
      message.error(err.message || "加载版本失败");
      setSummaries([]);
    } finally {
      setLoading(false);
    }
  };

  const loadHistory = async (alphaId: string) => {
    setHistoryLoading(true);
    setSelectedAlphaId(alphaId);
    try {
      const res = await fetchAlphaVersions(alphaId);
      setVersionHistory(res.versions || []);
    } catch (err: any) {
      message.error(err.message || "加载版本历史失败");
      setVersionHistory([]);
    } finally {
      setHistoryLoading(false);
    }
  };

  const handleCommit = async () => {
    if (!selectedAlphaId || !newExpression.trim()) {
      message.warning("请填写新表达式");
      return;
    }
    setCommitting(true);
    try {
      await commitAlphaVersion(selectedAlphaId, {
        new_expression: newExpression,
        reason: commitReason || "Manual commit",
        market_regime: "sideways",
      });
      message.success("版本已提交");
      setCommitVisible(false);
      setNewExpression("");
      setCommitReason("");
      loadSummaries();
      if (selectedAlphaId) loadHistory(selectedAlphaId);
    } catch (err: any) {
      message.error(err.message || "提交失败");
    } finally {
      setCommitting(false);
    }
  };

  const handleRollback = async (targetVersion: number) => {
    if (!selectedAlphaId) return;
    setRollingBack(true);
    try {
      await rollbackAlphaVersion(selectedAlphaId, targetVersion);
      message.success(`已回滚到 v${targetVersion}`);
      setRollbackVisible(false);
      loadHistory(selectedAlphaId);
      loadSummaries();
    } catch (err: any) {
      message.error(err.message || "回滚失败");
    } finally {
      setRollingBack(false);
    }
  };

  const actionColor: Record<string, string> = {
    create: "green", mutate: "blue", crossover: "purple",
    rollback: "orange", archive: "red",
  };

  const versionColumns: ColumnsType<AlphaVersion> = [
    {
      title: "Version",
      dataIndex: "version",
      width: 80,
      render: (v: number) => <Tag color="blue">v{v}</Tag>,
    },
    {
      title: "Action",
      dataIndex: "action",
      width: 100,
      render: (action: string) => (
        <Tag color={actionColor[action] || "default"}>{action}</Tag>
      ),
    },
    {
      title: "Expression",
      dataIndex: "expression",
      ellipsis: true,
      width: 250,
      render: (expr: string) => <code style={{ color: "#38bdf8", fontSize: 12 }}>{expr?.slice(0, 60)}</code>,
    },
    {
      title: "Reason",
      dataIndex: "reason",
      ellipsis: true,
    },
    {
      title: "Market Regime",
      dataIndex: "market_regime_at_creation",
      width: 120,
      render: (r: string) => <Tag>{r}</Tag>,
    },
    {
      title: "Committed At",
      dataIndex: "committed_at",
      width: 180,
      render: (t: string) => new Date(t).toLocaleString(),
    },
    {
      title: "Actions",
      width: 100,
      render: (_: any, record: AlphaVersion) => (
        <Button
          type="link"
          size="small"
          icon={<RollbackOutlined />}
          onClick={() => {
            setRollbackTarget(record.version);
            setRollbackVisible(true);
          }}
          title="Rollback to this version"
        >
          Rollback
        </Button>
      ),
    },
  ];

  const summaryColumns: ColumnsType<VersionSummary> = [
    { title: "Alpha ID", dataIndex: "alpha_id", width: 120, render: (id: string) => <Tag color="blue">{id}</Tag> },
    {
      title: "Total",
      dataIndex: "total_versions",
      width: 80,
      render: (v: number) => <Tag color="green">{v}</Tag>,
    },
    {
      title: "Latest",
      dataIndex: "latest_version",
      width: 90,
      render: (v: number) => <Tag>v{v}</Tag>,
    },
    {
      title: "Expression",
      dataIndex: "latest_expression",
      ellipsis: true,
      render: (expr: string) => <code style={{ color: "#38bdf8", fontSize: 12 }}>{expr?.slice(0, 50)}</code>,
    },
  ];

  return (
    <Space direction="vertical" style={{ width: "100%" }}>
      <Title level={3} style={{ margin: 0 }}>
        <BranchesOutlined /> Alpha 版本控制
      </Title>

      <Alert
        type="info"
        message="Git-like Version Control"
        description="Track alpha expression changes over time with commit history, performance deltas, and rollback capability."
        style={{ borderRadius: 8 }}
      />

      {/* Alpha list */}
      <Card
        title={`Tracked Alphas (${summaries.length})`}
        bordered={false}
        loading={loading}
        extra={
          <Button type="primary" icon={<ThunderboltOutlined />} onClick={loadSummaries}>
            Refresh
          </Button>
        }
      >
        <Table
          columns={summaryColumns}
          dataSource={summaries}
          rowKey={(r) => r.alpha_id}
          pagination={{ pageSize: 10 }}
          size="small"
          onRow={(record) => ({
            style: { cursor: "pointer" },
            onClick: () => loadHistory(record.alpha_id),
          })}
        />
      </Card>

      {/* Selected alpha detail */}
      {selectedAlphaId && (
        <>
          <Row gutter={16}>
            <Col span={8}>
              <Card bordered={false}>
                <Statistic title="Total Versions" value={versionHistory.length} />
              </Card>
            </Col>
            <Col span={8}>
              <Card bordered={false}>
                <Statistic title="Alpha ID" value={selectedAlphaId} prefix={<HistoryOutlined />} />
              </Card>
            </Col>
            <Col span={8}>
              <Card bordered={false} style={{ textAlign: "right" }}>
                <Space>
                  <Button
                    type="primary"
                    icon={<BranchesOutlined />}
                    onClick={() => {
                      setCommitVisible(true);
                    }}
                  >
                    New Commit
                  </Button>
                </Space>
              </Card>
            </Col>
          </Row>

          {versionHistory.length > 0 && (
            <Card title="Version History" bordered={false} loading={historyLoading}>
              <Table
                columns={versionColumns}
                dataSource={versionHistory}
                rowKey={(r) => `v${r.version}`}
                pagination={false}
                size="small"
                scroll={{ y: 400 }}
              />
            </Card>
          )}
        </>
      )}

      {/* Commit Modal */}
      <Modal
        title="Commit New Version"
        open={commitVisible}
        onOk={handleCommit}
        onCancel={() => setCommitVisible(false)}
        confirmLoading={committing}
        okText="Commit"
      >
        <Space direction="vertical" style={{ width: "100%" }}>
          <Descriptions title="Current Alpha" bordered size="small" column={1}>
            <Descriptions.Item label="ID">{selectedAlphaId}</Descriptions.Item>
          </Descriptions>
          <div style={{ marginBottom: 12 }}>
            <label style={{ display: "block", marginBottom: 4, fontWeight: 600 }}>New Expression <span style={{ color: "#ef4444" }}>*</span></label>
            <TextArea
              rows={4}
              value={newExpression}
              onChange={(e) => setNewExpression(e.target.value)}
              placeholder="Enter the new alpha expression..."
            />
          </div>
          <div style={{ marginBottom: 0 }}>
            <label style={{ display: "block", marginBottom: 4, fontWeight: 600 }}>Reason</label>
            <Input
              value={commitReason}
              onChange={(e) => setCommitReason(e.target.value)}
              placeholder="e.g., Increased window from 5 to 10"
            />
          </div>
        </Space>
      </Modal>

      {/* Rollback Modal */}
      <Modal
        title={`Confirm Rollback to v${rollbackTarget}`}
        open={rollbackVisible}
        okText="Rollback"
        cancelText="Cancel"
        onOk={() => handleRollback(rollbackTarget)}
        onCancel={() => setRollbackVisible(false)}
        confirmLoading={rollingBack}
      >
        <Alert
          type="warning"
          message="This will create a new version based on v"
          description={`Rolling back to version ${rollbackTarget}. The current expression will be preserved as a new version.`}
        />
      </Modal>
    </Space>
  );
};

export default VersionsPage;
