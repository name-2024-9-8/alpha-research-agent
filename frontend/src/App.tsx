import React, { useState } from "react";
import {
  Layout,
  Menu,
  ConfigProvider,
  theme,
  Button,
  Space,
  Badge,
} from "antd";
import {
  DashboardOutlined,
  ExperimentOutlined,
  UnorderedListOutlined,
  FileTextOutlined,
  ClusterOutlined,
  TeamOutlined,
  SearchOutlined,
  CloudServerOutlined,
  MenuFoldOutlined,
  MenuUnfoldOutlined,
} from "@ant-design/icons";
import type { MenuProps } from "antd";
import Dashboard from "./pages/Dashboard";
import AlphaGeneration from "./pages/AlphaGeneration";
import AlphaList from "./pages/AlphaList";
import AlphaDetail from "./pages/AlphaDetail";
import Evolution from "./pages/Evolution";
import Portfolio from "./pages/Portfolio";
import KnowledgeSearch from "./pages/KnowledgeSearch";
import { checkHealth } from "./services/api";

const { Header, Sider, Content } = Layout;

type PageKey =
  | "dashboard"
  | "generate"
  | "list"
  | "detail"
  | "evolution"
  | "portfolio"
  | "knowledge"
  | "health";

interface MenuItem {
  key: PageKey;
  icon: React.ReactNode;
  label: string;
}

const menuItems: MenuItem[] = [
  { key: "dashboard", icon: <DashboardOutlined />, label: "仪表盘" },
  { key: "generate", icon: <ExperimentOutlined />, label: "Alpha 生成" },
  { key: "list", icon: <UnorderedListOutlined />, label: "Alpha 列表" },
  { key: "evolution", icon: <ClusterOutlined />, label: "进化引擎" },
  { key: "portfolio", icon: <TeamOutlined />, label: "组合优化" },
  { key: "knowledge", icon: <SearchOutlined />, label: "知识库" },
  { key: "health", icon: <CloudServerOutlined />, label: "服务状态" },
];

const App: React.FC = () => {
  const [collapsed, setCollapsed] = useState(false);
  const [current, setCurrent] = useState<PageKey>("dashboard");
  const [selectedAlphaId, setSelectedAlphaId] = useState<string | undefined>();

  const getTitle = (key: PageKey): string => {
    const map: Record<PageKey, string> = {
      dashboard: "Alpha Research 仪表盘",
      generate: "Alpha 表达式生成",
      list: "Alpha 列表",
      detail: selectedAlphaId ? `Alpha 详情 - ${selectedAlphaId}` : "Alpha 详情",
      evolution: "进化引擎",
      portfolio: "组合优化",
      knowledge: "知识库搜索",
      health: "服务状态检测",
    };
    return map[key];
  };

  const renderPage = (): React.ReactNode => {
    switch (current) {
      case "dashboard":
        return <Dashboard />;
      case "generate":
        return <AlphaGeneration />;
      case "list":
        return <AlphaList onSelectAlpha={(id) => { setSelectedAlphaId(id); setCurrent("detail"); }} />;
      case "detail":
        return <AlphaDetail alphaId={selectedAlphaId} onBack={() => setCurrent("list")} />;
      case "evolution":
        return <Evolution />;
      case "portfolio":
        return <Portfolio />;
      case "knowledge":
        return <KnowledgeSearch />;
      case "health":
        return <HealthCheck />;
      default:
        return <Dashboard />;
    }
  };

  return (
    <ConfigProvider
      theme={{
        algorithm: theme.darkAlgorithm,
        token: {
          colorBgContainer: "#1e293b",
          colorBgLayout: "#0f172a",
          colorPrimary: "#3b82f6",
          colorText: "#e2e8f0",
        },
      }}
    >
      <Layout style={{ minHeight: "100vh" }}>
        <Sider
          collapsible
          collapsed={collapsed}
          onCollapse={(value) => setCollapsed(value)}
          width={200}
          style={{
            background: "#1e293b",
            overflow: "auto",
            height: "100vh",
            position: "fixed",
            left: 0,
            top: 0,
            bottom: 0,
          }}
        >
          <div style={{ padding: "20px 16px", textAlign: "center" }}>
            <span
              style={{
                fontSize: collapsed ? 14 : 16,
                fontWeight: 700,
                color: "#3b82f6",
                whiteSpace: "nowrap",
              }}
            >
              Alpha Agent
            </span>
          </div>
          <Menu
            theme="dark"
            mode="inline"
            selectedKeys={[current]}
            items={menuItems.map(({ key, icon, label }) => ({ key, icon, label }))}
            onClick={({ key }) => setCurrent(key as PageKey)}
          />
        </Sider>
        <Layout
          style={{ marginLeft: collapsed ? 80 : 200, transition: "margin-left 0.2s" }}
        >
          <Header
            style={{
              background: "#1e293b",
              padding: "0 24px",
              display: "flex",
              alignItems: "center",
              justifyContent: "space-between",
              borderBottom: "1px solid #334155",
              position: "sticky",
              top: 0,
              zIndex: 10,
            }}
          >
            <Space>
              {collapsed ? (
                <MenuUnfoldOutlined
                  onClick={() => setCollapsed(false)}
                  style={{ fontSize: 18, cursor: "pointer", color: "#94a3b8" }}
                />
              ) : (
                <MenuFoldOutlined
                  onClick={() => setCollapsed(true)}
                  style={{ fontSize: 18, cursor: "pointer", color: "#94a3b8" }}
                />
              )}
              <Badge count={current === "list" ? "New" : 0}>
                <h1
                  style={{
                    margin: 0,
                    fontSize: 18,
                    fontWeight: 600,
                    color: "#f1f5f9",
                  }}
                >
                  {getTitle(current)}
                </h1>
              </Badge>
            </Space>
            <Space>
              <Button
                type="text"
                icon={<Badge dot color="#22c55e" />}
                style={{ color: "#22c55e" }}
                onClick={() => setCurrent("health")}
              />
            </Space>
          </Header>
          <Content
            style={{
              margin: 24,
              padding: 24,
              background: "#1e293b",
              borderRadius: 8,
              minHeight: "calc(100vh - 100px)",
            }}
          >
            {renderPage()}
          </Content>
        </Layout>
      </Layout>
    </ConfigProvider>
  );
};

// ── Health Check Page (inline) ─────────────────────────────────────

const HealthCheck: React.FC = () => {
  const [status, setStatus] = useState<string>("checking");
  const [data, setData] = useState<Record<string, any>>({});

  React.useEffect(() => {
    checkHealth()
      .then((res) => {
        setData(res);
        setStatus("ok");
      })
      .catch(() => setStatus("error"));
  }, []);

  return (
    <div style={{ textAlign: "center", padding: "40px 0" }}>
      <h2>后端服务状态</h2>
      {status === "checking" && <p>检测中...</p>}
      {status === "ok" && (
        <div>
          <p style={{ color: "#22c55e", fontSize: 24 }}>OK</p>
          <pre style={{ background: "#0f172a", padding: 16, borderRadius: 4, textAlign: "left" }}>
            {JSON.stringify(data, null, 2)}
          </pre>
        </div>
      )}
      {status === "error" && <p style={{ color: "#ef4444" }}>后端服务不可达，请确认 http://localhost:8000 正在运行</p>}
    </div>
  );
};

export default App;
