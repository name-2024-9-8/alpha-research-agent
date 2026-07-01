import React, { useEffect, useState } from "react";
import { Card, Table, Tag, Input, Select, Button, Space, message } from "antd";
import { SearchOutlined, EyeOutlined } from "@ant-design/icons";
import type { ColumnsType } from "antd/es/table";
import { fetchAlphas, type AlphaExpression } from "../services/api";

interface Props {
  onSelectAlpha: (id: string) => void;
}

const stages = [
  { value: "idea", label: "Idea" },
  { value: "testing", label: "Testing" },
  { value: "qualified", label: "Qualified" },
  { value: "submitted", label: "Submitted" },
  { value: "approved", label: "Approved" },
];

const AlphaList: React.FC<Props> = ({ onSelectAlpha }) => {
  const [alphas, setAlphas] = useState<AlphaExpression[]>([]);
  const [total, setTotal] = useState(0);
  const [loading, setLoading] = useState(false);
  const [search, setSearch] = useState("");
  const [regionFilter, setRegionFilter] = useState<string>();
  const [stageFilter, setStageFilter] = useState<string>();
  const [pagination, setPagination] = useState({ current: 1, pageSize: 20 });

  const loadData = async () => {
    setLoading(true);
    try {
      const res = await fetchAlphas({
        region: regionFilter,
        stage: stageFilter,
        limit: pagination.pageSize,
        offset: (pagination.current - 1) * pagination.pageSize,
      });
      setAlphas(res.alphas);
      setTotal(res.total);
    } catch (err: any) {
      message.error(err.message || "加载失败");
    } finally {
      setLoading(false);
    }
  };

  // Client-side search filter
  const filteredAlphas = alphas.filter((a) => {
    if (!search) return true;
    const q = search.toLowerCase();
    return (
      (a.id || "").toLowerCase().includes(q) ||
      (a.expression || "").toLowerCase().includes(q) ||
      (a.hypothesis || "").toLowerCase().includes(q) ||
      (a.logic_explanation || "").toLowerCase().includes(q) ||
      (a.tags || []).some((t) => t.toLowerCase().includes(q))
    );
  });

  useEffect(() => {
    loadData();
  }, [pagination, regionFilter, stageFilter]);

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
      width: 300,
      ellipsis: true,
      render: (expr: string) => <code style={{ color: "#38bdf8" }}>{expr}</code>,
    },
    {
      title: "区域",
      dataIndex: "region",
      width: 80,
      render: (r: string) => (
        <Tag color={r === "China" ? "blue" : "green"}>{r}</Tag>
      ),
    },
    { title: "股票池", dataIndex: "universe", width: 120 },
    {
      title: "Fitness",
      dataIndex: "fitness",
      width: 100,
      render: (v: number) => (v ? v.toFixed(4) : "-"),
    },
    {
      title: "IC IR",
      dataIndex: "os_fitness",
      width: 90,
      render: (v: number) => (v ? v.toFixed(4) : "-"),
    },
    {
      title: "阶段",
      dataIndex: "stage",
      width: 100,
      render: (s: string) => (
        <Tag color={s === "qualified" ? "gold" : s === "approved" ? "purple" : "default"}>
          {s}
        </Tag>
      ),
    },
    {
      title: "操作",
      width: 80,
      render: (_, record) => (
        <Button
          type="text"
          icon={<EyeOutlined />}
          onClick={() => record.id && onSelectAlpha(record.id)}
        />
      ),
    },
  ];

  return (
    <Space direction="vertical" size="small" style={{ width: "100%" }}>
      <Card bordered={false}>
        <Space wrap>
          <Input
            placeholder="搜索表达式..."
            prefix={<SearchOutlined />}
            style={{ width: 250 }}
            allowClear
            onChange={(e) => setSearch(e.target.value)}
          />
          <Select
            placeholder="区域"
            allowClear
            style={{ width: 150 }}
            onChange={setRegionFilter}
            options={[
              { value: "USA", label: "美国" },
              { value: "China", label: "中国" },
            ]}
          />
          <Select
            placeholder="阶段"
            allowClear
            style={{ width: 150 }}
            onChange={setStageFilter}
            options={stages}
          />
          <Button type="primary" onClick={loadData}>
            刷新
          </Button>
        </Space>
      </Card>

      <Card bordered={false}>
        <Table
          columns={columns}
          dataSource={filteredAlphas}
          rowKey={(r) => r.id || r.expression}
          loading={loading}
          scroll={{ x: 1200 }}
          pagination={{
            ...pagination,
            total: filteredAlphas.length,
            showSizeChanger: true,
            showTotal: (t) => `共 ${t} 条`,
            onChange: (p, ps) => setPagination({ current: p, pageSize: ps }),
          }}
        />
      </Card>
    </Space>
  );
};

export default AlphaList;
