import React, { useState, useEffect } from "react";
import {
  Layout, Menu, ConfigProvider, theme, Button, Space, Typography,
  Badge,
} from "antd";
import {
  DashboardOutlined,
  ExperimentOutlined,
  UnorderedListOutlined,
  ClusterOutlined,
  TeamOutlined,
  SearchOutlined,
  CloudServerOutlined,
  MenuFoldOutlined,
  MenuUnfoldOutlined,
  BranchesOutlined,
  RobotOutlined,
  BugOutlined,
} from "@ant-design/icons";
import type { MenuProps } from "antd";
import Dashboard from "./pages/Dashboard";
import AlphaGeneration from "./pages/AlphaGeneration";
import AlphaList from "./pages/AlphaList";
import AlphaDetail from "./pages/AlphaDetail";
import Evolution from "./pages/Evolution";
import Portfolio from "./pages/Portfolio";
import KnowledgeSearch from "./pages/KnowledgeSearch";
import { checkHealth, runPipeline } from "./services/api";

const { Header, Sider, Content } = Layout;

type PageKey =
  | "dashboard"
  | "generate"
  | "list"
  | "detail"
  | "evolution"
  | "portfolio"
  | "knowledge"
  | "health"
  | "pipeline"
  | "versions"
  | "doctor";

interface MenuItem {
  key: PageKey;
  icon: React.ReactNode;
  label: string;
  group?: string;
}

const menuItems: MenuItem[] = [
  { key: "dashboard", icon: <DashboardOutlined />, label: "仪表盘", group: "概览" },
  { key: "pipeline", icon: <RobotOutlined />, label: "全链路流水线", group: "研究" },
  { key: "generate", icon: <ExperimentOutlined />, label: "Alpha 生成", group: "研究" },
  { key: "doctor", icon: <BugOutlined />, label: "Alpha 医生", group: "研究" },
  { key: "list", icon: <UnorderedListOutlined />, label: "Alpha 列表", group: "管理" },
  { key: "evolution", icon: <ClusterOutlined />, label: "进化实验室", group: "管理" },
  { key: "versions", icon: <BranchesOutlined />, label: "版本控制", group: "管理" },
  { key: "portfolio", icon: <TeamOutlined />, label: "组合优化", group: "投资" },
  { key: "knowledge", icon: <SearchOutlined />, label: "知识库", group: "学习" },
  { key: "health", icon: <CloudServerOutlined />, label: "服务状态", group: "系统" },
];

const App: React.FC = () => {
  const [collapsed, setCollapsed] = useState(false);
  const [current, setCurrent] = useState<PageKey>("dashboard");
  const [selectedAlphaId, setSelectedAlphaId] = useState<string | undefined>();
  const [healthStatus, setHealthStatus] = useState<"ok" | "error" | "checking">("checking");

  // Hash-based routing for quick-action buttons
  useEffect(() => {
    const onHashChange = () => {
      const hash = window.location.hash.replace("#/", "") as PageKey;
      if (menuItems.some((m) => m.key === hash)) {
        setCurrent(hash);
      }
    };
    window.addEventListener("hashchange", onHashChange);
    onHashChange(); // handle initial hash
    return () => window.removeEventListener("hashchange", onHashChange);
  }, []);

  useEffect(() => {
    checkHealth().then(() => setHealthStatus("ok")).catch(() => setHealthStatus("error"));
  }, []);

  const getTitle = (key: PageKey): string => {
    const map: Record<PageKey, string> = {
      dashboard: "Alpha Research Factory v2.0",
      generate: "Alpha 表达式生成器",
      list: "Alpha 列表",
      detail: selectedAlphaId ? `Alpha 详情 — ${selectedAlphaId}` : "Alpha 详情",
      evolution: "进化实验室",
      portfolio: "组合优化器",
      knowledge: "知识库检索",
      health: "服务状态",
      pipeline: "全链路研究流水线",
      versions: "Alpha 版本控制",
      doctor: "Alpha 医生",
    };
    return map[key];
  };

  const renderPage = (): React.ReactNode => {
    switch (current) {
      case "dashboard": return <Dashboard />;
      case "generate": return <AlphaGeneration />;
      case "list": return <AlphaList onSelectAlpha={(id) => { setSelectedAlphaId(id); setCurrent("detail"); }} />;
      case "detail": return <AlphaDetail alphaId={selectedAlphaId} onBack={() => setCurrent("list")} />;
      case "evolution": return <Evolution />;
      case "portfolio": return <Portfolio />;
      case "knowledge": return <KnowledgeSearch />;
      case "health": return <HealthCheck status={healthStatus} />;
      case "pipeline": return <PipelinePage />;
      case "versions": return <VersionsPage />;
      case "doctor": return <DoctorPage />;
      default: return <Dashboard />;
    }
  };

  // Group menu items
  const groups = ["概览", "研究", "管理", "投资", "学习", "系统"];
  const groupedMenu = groups.map(group => ({
    label: group,
    type: "group" as const,
    children: menuItems.filter(m => m.group === group).map(({ key, icon, label }) => ({ key, icon, label })),
  }));

  return (
    <ConfigProvider
      theme={{
        algorithm: theme.darkAlgorithm,
        token: {
          colorBgContainer: "#0f172a",
          colorBgLayout: "#020617",
          colorPrimary: "#6366f1",
          colorText: "#e2e8f0",
          colorTextSecondary: "#94a3b8",
        },
      }}
    >
      <Layout style={{ minHeight: "100vh" }}>
        <Sider
          collapsible
          collapsed={collapsed}
          onCollapse={(value) => setCollapsed(value)}
          width={220}
          style={{
            background: "#0f172a",
            overflow: "auto",
            height: "100vh",
            position: "fixed",
            left: 0,
            top: 0,
            bottom: 0,
            borderRight: "1px solid #1e293b",
          }}
        >
          <div style={{ padding: "20px 16px", textAlign: "center", borderBottom: "1px solid #1e293b" }}>
            <span style={{ fontSize: 16, fontWeight: 700, color: "#6366f1", whiteSpace: "nowrap" }}>
              Alpha Factory
            </span>
          </div>
          <Menu
            theme="dark"
            mode="inline"
            selectedKeys={[current]}
            items={menuItems.map(({ key, icon, label }) => ({ key, icon, label }))}
            onClick={({ key }) => setCurrent(key as PageKey)}
            style={{ background: "transparent", border: "none" }}
          />
        </Sider>
        <Layout
          style={{ marginLeft: collapsed ? 80 : 220, transition: "margin-left 0.2s" }}
        >
          <Header
            style={{
              background: "#0f172a",
              padding: "0 24px",
              display: "flex",
              alignItems: "center",
              justifyContent: "space-between",
              borderBottom: "1px solid #1e293b",
              position: "sticky",
              top: 0,
              zIndex: 10,
            }}
          >
            <Space>
              {collapsed ? (
                <MenuUnfoldOutlined onClick={() => setCollapsed(false)} style={{ fontSize: 18, cursor: "pointer", color: "#94a3b8" }} />
              ) : (
                <MenuFoldOutlined onClick={() => setCollapsed(true)} style={{ fontSize: 18, cursor: "pointer", color: "#94a3b8" }} />
              )}
              <Typography.Title level={4} style={{ margin: 0, color: "#f1f5f9", fontSize: 16 }}>
                {getTitle(current)}
              </Typography.Title>
            </Space>
            <Space>
              <Badge dot color={healthStatus === "ok" ? "#22c55e" : healthStatus === "error" ? "#ef4444" : "#eab308"}>
                <Button type="text" icon={<CloudServerOutlined />} onClick={() => setCurrent("health")} />
              </Badge>
            </Space>
          </Header>
          <Content
            style={{
              margin: 24,
              padding: 24,
              background: "#0f172a",
              borderRadius: 8,
              minHeight: "calc(100vh - 64px)",
              border: "1px solid #1e293b",
            }}
          >
            {renderPage()}
          </Content>
        </Layout>
      </Layout>
    </ConfigProvider>
  );
};

// ── Inline Pages ──────────────────────────────────────────────────

const HealthCheck: React.FC<{ status: string }> = ({ status }) => {
  const [data, setData] = useState<any>(null);
  const [error, setError] = useState<string>("");
  useEffect(() => {
    checkHealth()
      .then(setData)
      .catch((e) => setError(e.message || "后端服务不可达"));
  }, []);
  return (
    <div style={{ textAlign: "center", padding: "40px 0" }}>
      <h2>后端服务状态</h2>
      {status === "ok" && data && <pre style={{ background: "#020617", padding: 16, borderRadius: 4, textAlign: "left", color: "#22c55e" }}>{JSON.stringify(data, null, 2)}</pre>}
      {status === "error" && <p style={{ color: "#ef4444" }}>后端服务不可达: {error || "请确保后端已在 8888 端口启动"}</p>}
    </div>
  );
};

const PipelinePage: React.FC = () => {
  const [running, setRunning] = useState(false);
  const [result, setResult] = useState<any>(null);
  const handleRun = async () => {
    setRunning(true);
    try {
      const res = await runPipeline({
        hypothesis: "Volume anomaly predicts short-term reversal",
        region: "USA",
        universe: "USA_3000",
        max_count: 10,
        min_ic_ir_threshold: 0.03,
        do_critic: true,
        do_evolve: false,
        do_predict: true,
      });
      setResult(res);
    } catch (e: any) {
      console.error(e);
    }
    setRunning(false);
  };
  return (
    <Space direction="vertical" style={{ width: "100%" }}>
      <Button type="primary" size="large" loading={running} onClick={handleRun}>
        Run Full Research Pipeline
      </Button>
      {result && <pre style={{ background: "#020617", padding: 16, borderRadius: 4, textAlign: "left", maxWidth: "100%", overflow: "auto" }}>{JSON.stringify(result, null, 2)}</pre>}
    </Space>
  );
};

const VersionsPage: React.FC = () => {
  const [versions, setVersions] = useState<any[]>([]);
  const [loading, setLoading] = useState(true);
  useEffect(() => {
    import("./services/api")
      .then((api) => api.listAllVersions().then((r) => r.versions).finally(() => setLoading(false)))
      .catch(() => setLoading(false));
  }, []);
  return (
    <Space direction="vertical" style={{ width: "100%" }}>
      <Button type="primary" icon={<BranchesOutlined />} loading={loading} onClick={() => window.location.reload()}>
        刷新版本列表
      </Button>
      {versions.length === 0 ? (
        <p style={{ color: "#94a3b8", textAlign: "center", padding: 40 }}>暂无版本记录</p>
      ) : (
        <pre style={{ background: "#020617", padding: 16, borderRadius: 4, textAlign: "left" }}>{JSON.stringify(versions, null, 2)}</pre>
      )}
    </Space>
  );
};

const DoctorPage: React.FC = () => (
  <div style={{ textAlign: "center", padding: 40, color: "#94a3b8" }}>
    <BugOutlined style={{ fontSize: 48, marginBottom: 16 }} />
    <p>Alpha Doctor — Deep diagnosis and prescription for underperforming alphas</p>
  </div>
);

export default App;
