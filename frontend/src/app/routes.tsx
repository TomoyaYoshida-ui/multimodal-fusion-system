import { type FC, lazy } from "react";
import { createBrowserRouter } from "react-router";
import { Layout } from "./components/Layout";

const Dashboard = lazy(() => import("./pages/Dashboard").then(m => ({ default: m.Dashboard })));
const FileManagement = lazy(() => import("./pages/FileManagement").then(m => ({ default: m.FileManagement })));
const SemanticSearch = lazy(() => import("./pages/SemanticSearch").then(m => ({ default: m.SemanticSearch })));
const SmartChat = lazy(() => import("./pages/SmartChat").then(m => ({ default: m.SmartChat })));
const KnowledgeGraph = lazy(() => import("./pages/KnowledgeGraph").then(m => ({ default: m.KnowledgeGraph })));

export type PageRouteDef = {
  matchPath: string;
  path?: string;
  index?: boolean;
  Component: FC;
  /** 离开后保持挂载，保留组件 state */
  persist: boolean;
};

export const PAGE_ROUTES: PageRouteDef[] = [
  { matchPath: "/", index: true, Component: Dashboard, persist: false },
  { matchPath: "/files", path: "files", Component: FileManagement, persist: true },
  { matchPath: "/search", path: "search", Component: SemanticSearch, persist: true },
  { matchPath: "/chat", path: "chat", Component: SmartChat, persist: true },
  { matchPath: "/graph", path: "graph", Component: KnowledgeGraph, persist: true },
];

function EmptyRoute() {
  return null;
}

export const router = createBrowserRouter([
  {
    path: "/",
    Component: Layout,
    children: PAGE_ROUTES.map(({ path, index }) => ({
      ...(index ? { index: true } : { path }),
      Component: EmptyRoute,
    })),
  },
]);
