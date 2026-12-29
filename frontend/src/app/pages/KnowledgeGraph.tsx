import { FC, useEffect, useMemo, useState, useRef, useCallback } from "react";
import { 
  Network, 
  Filter, 
  Settings2,
  BrainCircuit,
  FileText,
  Search,
  ZoomIn,
  ZoomOut,
  Focus,
  List,
  X,
  ArrowRight,
  Unlink2,
  ChevronDown,
  ChevronRight,
  PieChart
} from "lucide-react";
import ForceGraph3D from "react-force-graph-3d";
import {
  DEFAULT_DATABASE_ID,
  EntityItem,
  getFileDownloadUrl,
  queryFullGraph,
  GraphViewMode,
  SubgraphNode,
  SubgraphEdge,
  queryCommunityHierarchy,
  queryCommunityReport,
  CommunityLevel,
  CommunityReport,
  CommunityHierarchyResponse,
} from "../api/client";
import { usePageVisible } from "../components/KeepAliveOutlet";

const TYPE_COLORS = ["#2563eb", "#7c3aed", "#059669", "#ea580c", "#db2777", "#0284c7"];

const ENTITY_TYPE_LABELS: Record<string, string> = {
  paper: "论文",
  person: "人物",
  organization: "机构",
  location: "地点",
  concept: "概念",
  event: "事件",
  time: "时间",
  product: "产品",
  other: "其他",
};

function entityTypeLabel(type: string): string {
  return ENTITY_TYPE_LABELS[type] || type;
}

function getEntityDisplayName(entity: Pick<EntityItem, "name" | "properties">): string {
  const props = (entity.properties || {}) as Record<string, unknown>;
  const display = props.display_name;
  if (typeof display === "string" && display.trim()) {
    return display.trim();
  }
  return entity.name;
}

export const KnowledgeGraph: FC = () => {
  const isPageVisible = usePageVisible();
  const [entities, setEntities] = useState<EntityItem[]>([]);
  const [selectedEntity, setSelectedEntity] = useState<EntityItem | null>(null);
  const [subgraphStats, setSubgraphStats] = useState({ nodes: 0, edges: 0 });
  const [errorMessage, setErrorMessage] = useState("");
  const [isLoading, setIsLoading] = useState(false);
  const [graphData, setGraphData] = useState<{ nodes: SubgraphNode[]; links: any[] }>({ nodes: [], links: [] });
  const [autoRotate, setAutoRotate] = useState(false);
  const [dimensions, setDimensions] = useState({ width: 800, height: 600 });
  const [showFilterPanel, setShowFilterPanel] = useState(false);
  const [showSettingsPanel, setShowSettingsPanel] = useState(false);
  const [selectedCategories, setSelectedCategories] = useState<string[]>([]);
  const [nodeSize, setNodeSize] = useState(5);
  const [linkWidth, setLinkWidth] = useState(1.5);
  const [showLabels, setShowLabels] = useState(false);
  const [keyword, setKeyword] = useState("");
  const [isSearchingEntities, setIsSearchingEntities] = useState(false);
  const [showEntityTypes, setShowEntityTypes] = useState(true);
  const [showEntityList, setShowEntityList] = useState(true);
  const [graphMode, setGraphMode] = useState<GraphViewMode>("knowledge");
  const containerRef = useRef<HTMLDivElement>(null);
  const fgRef = useRef<any>();
  const graphNodesRef = useRef<any[]>([]);

  // ── 社区检测状态 ──
  const [communityLevels, setCommunityLevels] = useState<CommunityLevel[]>([]);
  const [selectedCommunityId, setSelectedCommunityId] = useState<string | null>(null);
  const [selectedCommunityReport, setSelectedCommunityReport] = useState<CommunityReport | null>(null);
  const [expandedCommunities, setExpandedCommunities] = useState<Set<string>>(new Set());
  const [showCommunityPanel, setShowCommunityPanel] = useState(false);

  useEffect(() => {
    const resizeObserver = new ResizeObserver((entries) => {
      for (let entry of entries) {
        setDimensions({
          width: entry.contentRect.width,
          height: entry.contentRect.height,
        });
      }
    });

    if (containerRef.current) {
      resizeObserver.observe(containerRef.current);
    }

    return () => resizeObserver.disconnect();
  }, []);

  useEffect(() => {
    let interval: ReturnType<typeof setInterval> | undefined;
    if (autoRotate && fgRef.current && isPageVisible) {
      let angle = 0;
      const distance = 300;
      interval = setInterval(() => {
        angle += 0.003;
        fgRef.current.cameraPosition({
          x: distance * Math.sin(angle),
          z: distance * Math.cos(angle)
        });
      }, 16);
    }
    return () => {
      if (interval) clearInterval(interval);
    };
  }, [autoRotate, isPageVisible]);

  const typeStats = useMemo(() => {
    const map = new Map<string, number>();
    entities.forEach((entity) => {
      map.set(entity.entity_type, (map.get(entity.entity_type) || 0) + 1);
    });
    return Array.from(map.entries());
  }, [entities]);

  const typeColorMap = useMemo(() => {
    const map = new Map<string, string>();
    typeStats.forEach(([type], index) => {
      map.set(type, TYPE_COLORS[index % TYPE_COLORS.length]);
    });
    return map;
  }, [typeStats]);

  useEffect(() => {
    if (typeStats.length > 0 && selectedCategories.length === 0) {
      setSelectedCategories(typeStats.map(([type]) => type));
    }
  }, [typeStats, selectedCategories.length]);

  const toggleCategory = (cat: string) => {
    setSelectedCategories(prev => 
      prev.includes(cat) ? prev.filter(c => c !== cat) : [...prev, cat]
    );
  };

  const filteredGraphData = useMemo(() => {
    if (!graphData.nodes.length) return { nodes: [], links: [] };
    
    const activeNodes = graphData.nodes.filter(n => selectedCategories.includes(n.entity_type));
    const activeNodeIds = new Set(activeNodes.map(n => n.entity_id));
    
    const activeLinks = graphData.links.filter(l => {
      const sourceId = typeof l.source === 'object' ? l.source.id : l.source;
      const targetId = typeof l.target === 'object' ? l.target.id : l.target;
      return activeNodeIds.has(sourceId) && activeNodeIds.has(targetId);
    });

    return { nodes: activeNodes, links: activeLinks };
  }, [graphData, selectedCategories]);

  useEffect(() => {
    graphNodesRef.current = graphData.nodes as any[];
  }, [graphData.nodes]);

  const matchedEntities = useMemo(() => {
    const normalizedKeyword = keyword.trim().toLowerCase();
    if (!normalizedKeyword) return [];
    return entities
      .filter((entity) => getEntityDisplayName(entity).toLowerCase().includes(normalizedKeyword))
      .slice(0, 8);
  }, [entities, keyword]);

  const relatedTopics = useMemo(() => {
    if (!selectedEntity || selectedEntity.entity_type !== "paper") {
      return [] as EntityItem[];
    }
    const paperId = selectedEntity.entity_id;
    const topicIds = new Set<string>();
    for (const link of graphData.links) {
      const sourceId = typeof link.source === "object"
        ? link.source.entity_id || link.source.id
        : link.source;
      const relation = link.relation || link.relation_type;
      if (sourceId === paperId && relation === "has_topic") {
        const targetId = typeof link.target === "object"
          ? link.target.entity_id || link.target.id
          : link.target;
        if (targetId) {
          topicIds.add(String(targetId));
        }
      }
    }
    return entities.filter(
      (entity) => topicIds.has(entity.entity_id) && entity.entity_type === "concept"
    );
  }, [selectedEntity, graphData.links, entities]);

  const toGraphData = useCallback(
    (graph: { nodes: SubgraphNode[]; edges: SubgraphEdge[] }) => ({
      nodes: graph.nodes.map((n) => {
        const props = (n.properties || {}) as Record<string, unknown>;
        const fileId = n.file_id || String(props.file_id || "");
        return {
          ...n,
          id: n.entity_id,
          file_id: fileId,
          properties: props,
        };
      }),
      links: graph.edges.map((e) => ({
        source: e.source,
        target: e.target,
        relation: e.relation_type,
      })),
    }),
    []
  );

  const mapGraphNodeToEntity = useCallback((node: SubgraphNode): EntityItem => {
    const props = (node.properties || {}) as Record<string, unknown>;
    const fileId = node.file_id || String(props.file_id || "");
    const fileIdsRaw = props.file_ids;
    const fileIds = Array.isArray(fileIdsRaw)
      ? fileIdsRaw.map(String)
      : fileId
        ? [fileId]
        : [];
    return {
      entity_id: node.entity_id,
      name: node.name,
      entity_type: node.entity_type,
      file_id: fileId,
      file_ids: fileIds,
      properties: props,
    };
  }, []);

  const focusEntityOnCanvas = useCallback((entityId: string) => {
    const graphInstanceData = fgRef.current?.graphData?.();
    const runtimeNodes = (graphInstanceData?.nodes || graphNodesRef.current) as any[];
    const targetNode = runtimeNodes.find(
      (node) => node?.entity_id === entityId || node?.id === entityId
    );
    if (!targetNode) {
      return;
    }

    const safeX = Number.isFinite(targetNode.x) ? targetNode.x : 0;
    const safeY = Number.isFinite(targetNode.y) ? targetNode.y : 0;
    const safeZ = Number.isFinite(targetNode.z) ? targetNode.z : 0;
    const distance = 42;
    const norm = Math.hypot(safeX, safeY, safeZ) || 1;
    const distRatio = 1 + distance / norm;

    fgRef.current?.cameraPosition(
      { x: safeX * distRatio, y: safeY * distRatio, z: safeZ * distRatio },
      { x: safeX, y: safeY, z: safeZ },
      900
    );
  }, []);

  const pickEntity = useCallback(async (entity: EntityItem) => {
    setSelectedEntity(entity);
    if (!selectedCategories.includes(entity.entity_type)) {
      setSelectedCategories((prev) => (
        prev.includes(entity.entity_type) ? prev : [...prev, entity.entity_type]
      ));
    }
    setTimeout(() => {
      focusEntityOnCanvas(entity.entity_id);
    }, 60);
  }, [focusEntityOnCanvas, selectedCategories]);

  const loadGraph = useCallback(async (mode: GraphViewMode = graphMode) => {
    setIsLoading(true);
    setErrorMessage("");
    try {
      const fullGraph = await queryFullGraph(DEFAULT_DATABASE_ID, mode);
      const mappedEntities = fullGraph.nodes.map(mapGraphNodeToEntity);
      setEntities(mappedEntities);
      const allTypes = [...new Set(mappedEntities.map((entity) => entity.entity_type))];
      setSelectedCategories(allTypes);
      setSubgraphStats({
        nodes: fullGraph.nodes.length,
        edges: fullGraph.edges.length,
      });
      setGraphData(toGraphData(fullGraph));
      if (mappedEntities.length > 0) {
        const firstEntity = mappedEntities[0];
        setSelectedEntity(firstEntity);
        setTimeout(() => {
          focusEntityOnCanvas(firstEntity.entity_id);
        }, 200);
      } else {
        setSelectedEntity(null);
      }
    } catch (error) {
      const message = error instanceof Error ? error.message : "图谱加载失败";
      setErrorMessage(message);
      setSubgraphStats({ nodes: 0, edges: 0 });
      setGraphData({ nodes: [], links: [] });
      setEntities([]);
      setSelectedEntity(null);
    } finally {
      setIsLoading(false);
    }
  }, [graphMode, focusEntityOnCanvas, mapGraphNodeToEntity, toGraphData]);

  useEffect(() => {
    void loadGraph(graphMode);
  }, [graphMode, loadGraph]);

  // ── 社区数据加载 ──
  const loadCommunities = useCallback(async () => {
    try {
      const resp = await queryCommunityHierarchy(DEFAULT_DATABASE_ID);
      setCommunityLevels(resp.levels || []);
    } catch {
      // 社区数据尚未生成时静默失败
    }
  }, []);

  useEffect(() => {
    if (showCommunityPanel) {
      void loadCommunities();
    }
  }, [showCommunityPanel, loadCommunities]);

  const loadCommunityReport = useCallback(async (communityId: string) => {
    try {
      const report = await queryCommunityReport(communityId);
      setSelectedCommunityReport(report);
      setSelectedCommunityId(communityId);
    } catch {
      setSelectedCommunityReport(null);
    }
  }, []);

  const toggleCommunityExpand = useCallback((communityId: string) => {
    setExpandedCommunities((prev) => {
      const next = new Set(prev);
      if (next.has(communityId)) {
        next.delete(communityId);
      } else {
        next.add(communityId);
      }
      return next;
    });
  }, []);

  const runEntitySearch = useCallback(async () => {
    setIsSearchingEntities(true);
    try {
      const normalizedKeyword = keyword.trim().toLowerCase();
      if (!normalizedKeyword) {
        return;
      }
      const matched = entities.find((entity) =>
        getEntityDisplayName(entity).toLowerCase().includes(normalizedKeyword)
      );
      if (matched) {
        await pickEntity(matched);
      } else {
        setErrorMessage("未找到匹配实体");
      }
    } finally {
      setIsSearchingEntities(false);
    }
  }, [entities, keyword, pickEntity]);

  // Track drag state to differentiate between click and drag
  const isDragging = useRef(false);

  const handleNodeClick = useCallback((node: any) => {
    if (!node || isDragging.current) return;
    
    // 修改为更近的距离，以确保突出显示选中的节点
    const distance = 40; 
    const safeX = Number.isFinite(node.x) ? node.x : 0;
    const safeY = Number.isFinite(node.y) ? node.y : 0;
    const safeZ = Number.isFinite(node.z) ? node.z : 0;
    const norm = Math.hypot(safeX, safeY, safeZ) || 1;
    const distRatio = 1 + distance / norm;

    if (fgRef.current) {
      // 增加过渡时间到 1200ms，让动画显得更平滑不突兀
      // 将 lookAt 的目标点设置为该节点的精确坐标，确保节点在中心
      fgRef.current.cameraPosition(
        { x: safeX * distRatio, y: safeY * distRatio, z: safeZ * distRatio },
        { x: safeX, y: safeY, z: safeZ },
        1200 
      );
    }

    const entity =
      entities.find((e) => e.entity_id === node.entity_id) ||
      mapGraphNodeToEntity(node as SubgraphNode);
    setSelectedEntity(entity);
  }, [entities, mapGraphNodeToEntity]);

  return (
    <div className="flex-1 flex overflow-hidden h-[calc(100vh-64px)] relative bg-transparent">
      {/* Left Sidebar - Ontology & Filter Panel */}
      <aside className="w-80 bg-white/70 dark:bg-zinc-900/70 backdrop-blur-2xl border-r border-white/50 dark:border-white/10 shadow-[8px_0_30px_rgb(0,0,0,0.04)] z-20 flex flex-col h-full flex-shrink-0 transition-transform duration-300">
        <div className="p-6 border-b border-zinc-200 dark:border-zinc-800/50 bg-white/30 dark:bg-zinc-800/30">
          <h2 className="text-[20px] font-bold text-zinc-800 dark:text-zinc-100 tracking-tight mb-1 flex items-center gap-2">
            <Network className="w-5 h-5 text-blue-500" />
            本体探索器
          </h2>
          <p className="text-xs text-zinc-500 dark:text-zinc-400">
            数据库 {DEFAULT_DATABASE_ID} • {entities.length} 个实体
          </p>
        </div>

        <div className="p-4 border-b border-zinc-200 dark:border-zinc-800/50 bg-white/20 dark:bg-zinc-900/20">
          <div className="relative">
            <Search className="absolute left-3 top-1/2 -translate-y-1/2 text-zinc-400 w-4 h-4" />
            <input 
              type="text" 
              placeholder="搜索实体..." 
              value={keyword}
              onChange={(e) => setKeyword(e.target.value)}
              className="w-full bg-white/50 dark:bg-zinc-800/50 border border-zinc-200 dark:border-zinc-700 rounded-xl pl-9 pr-4 py-2 text-sm text-zinc-800 dark:text-zinc-200 focus:outline-none focus:border-blue-400 focus:ring-1 focus:ring-blue-400 transition-all shadow-sm"
            />
            {keyword.trim().length > 0 && matchedEntities.length > 0 && (
              <div className="absolute top-full mt-2 w-full bg-white dark:bg-zinc-800 border border-zinc-200 dark:border-zinc-700 rounded-xl shadow-xl z-40 max-h-64 overflow-y-auto py-1 backdrop-blur-xl">
                {matchedEntities.map((entity) => (
                  <button
                    key={entity.entity_id}
                    onClick={() => {
                      setKeyword(entity.name);
                      void pickEntity(entity);
                    }}
                    className="w-full text-left px-4 py-2 hover:bg-blue-50 dark:hover:bg-zinc-700 transition-colors"
                  >
                    <div className="text-sm font-medium text-zinc-800 dark:text-zinc-200 truncate">{getEntityDisplayName(entity)}</div>
                    <div className="text-xs text-zinc-500 mt-0.5">{entityTypeLabel(entity.entity_type)}</div>
                  </button>
                ))}
              </div>
            )}
          </div>
          <button
            onClick={() => void runEntitySearch()}
            disabled={isSearchingEntities}
            className="w-full mt-3 bg-gradient-to-r from-blue-500 to-indigo-500 hover:from-blue-600 hover:to-indigo-600 text-white text-xs font-medium tracking-wide py-2.5 rounded-xl transition-all shadow-md flex items-center justify-center gap-2"
          >
            <span className="w-4 h-4 flex items-center justify-center">
              {isSearchingEntities ? (
                <span className="w-4 h-4 border-2 border-white border-t-transparent rounded-full animate-spin" />
              ) : (
                <Network className="w-4 h-4" />
              )}
            </span>
            同步图谱
          </button>
        </div>

        <div className="flex-1 overflow-y-auto p-4 flex flex-col custom-scrollbar">
          <div className="mb-6 flex flex-col min-h-0 flex-shrink-0">
            <button 
              onClick={() => setShowEntityTypes(!showEntityTypes)}
              className="flex items-center justify-between mb-2 w-full text-left group px-2"
            >
              <h3 className="text-xs font-bold text-zinc-500 dark:text-zinc-400 uppercase tracking-widest group-hover:text-blue-500 transition-colors flex items-center gap-1">
                <Filter className="w-3.5 h-3.5" /> 实体类型
              </h3>
              <div className="flex items-center gap-2">
                <span 
                  onClick={(e) => { e.stopPropagation(); setShowSettingsPanel(!showSettingsPanel); }}
                  className="text-zinc-400 hover:text-blue-500 transition-colors p-1"
                >
                  <Settings2 className="w-4 h-4" />
                </span>
              </div>
            </button>
            
            {showSettingsPanel && (
              <div className="mb-4 p-4 bg-white/50 dark:bg-zinc-800/50 rounded-xl border border-zinc-200 dark:border-zinc-700 space-y-4 shadow-sm">
                <div className="flex items-center justify-between">
                  <span className="text-sm text-zinc-600 dark:text-zinc-300">自动旋转</span>
                  <label className="flex items-center cursor-pointer">
                    <div className="relative">
                      <input type="checkbox" className="sr-only" checked={autoRotate} onChange={e => setAutoRotate(e.target.checked)} />
                      <div className={`block w-8 h-4 rounded-full transition-colors ${autoRotate ? 'bg-blue-500' : 'bg-zinc-300 dark:bg-zinc-600'}`}></div>
                      <div className={`absolute left-1 top-0.5 bg-white w-3 h-3 rounded-full transition-transform ${autoRotate ? 'translate-x-4' : ''}`}></div>
                    </div>
                  </label>
                </div>
                <div className="flex items-center justify-between">
                  <span className="text-sm text-zinc-600 dark:text-zinc-300">显示标签</span>
                  <label className="flex items-center cursor-pointer">
                    <div className="relative">
                      <input type="checkbox" className="sr-only" checked={showLabels} onChange={e => setShowLabels(e.target.checked)} />
                      <div className={`block w-8 h-4 rounded-full transition-colors ${showLabels ? 'bg-blue-500' : 'bg-zinc-300 dark:bg-zinc-600'}`}></div>
                      <div className={`absolute left-1 top-0.5 bg-white w-3 h-3 rounded-full transition-transform ${showLabels ? 'translate-x-4' : ''}`}></div>
                    </div>
                  </label>
                </div>
                <div>
                  <div className="flex justify-between mb-1">
                    <span className="text-xs text-zinc-500">节点大小 ({nodeSize})</span>
                  </div>
                  <input type="range" min="1" max="10" step="1" value={nodeSize} onChange={e => setNodeSize(Number(e.target.value))} className="w-full h-1 bg-zinc-200 dark:bg-zinc-700 rounded-sm appearance-none cursor-pointer accent-blue-500" />
                </div>
              </div>
            )}

            {showEntityTypes && (
              <div className="space-y-1.5 overflow-y-auto custom-scrollbar max-h-48 px-1">
                <div className="flex flex-wrap gap-2 px-1 pb-2">
                  {(
                    [
                      ["citation", "引用网络"],
                      ["knowledge", "正文知识"],
                      ["full", "全部参考文献"],
                    ] as const
                  ).map(([mode, label]) => (
                    <button
                      key={mode}
                      type="button"
                      onClick={() => setGraphMode(mode)}
                      className={`text-[11px] px-2 py-1 rounded-md border ${
                        graphMode === mode
                          ? "border-blue-400 bg-blue-50 text-blue-700"
                          : "border-zinc-200 text-zinc-600 hover:bg-zinc-50"
                      }`}
                    >
                      {label}
                    </button>
                  ))}
                </div>
                {typeStats.map(([type, count], index) => {
                  const colors = ['#2563eb', '#7c3aed', '#059669', '#ea580c', '#db2777', '#0284c7'];
                  const color = colors[index % colors.length];
                  return (
                    <label key={type} className="flex items-center justify-between p-2 rounded-lg hover:bg-white/60 dark:hover:bg-zinc-800/60 cursor-pointer group transition-colors border border-transparent hover:border-zinc-200 dark:hover:border-zinc-700">
                      <div className="flex items-center gap-3">
                        <input 
                          type="checkbox" 
                          checked={selectedCategories.includes(type)}
                          onChange={() => toggleCategory(type)}
                          className="rounded border-zinc-300 dark:border-zinc-600 text-blue-500 focus:ring-blue-500" 
                        />
                        <div className="w-2.5 h-2.5 rounded-full shadow-sm" style={{ backgroundColor: color }}></div>
                        <span className="text-sm text-zinc-700 dark:text-zinc-300 group-hover:text-blue-600 dark:group-hover:text-blue-400 transition-colors">{entityTypeLabel(type)}</span>
                      </div>
                      <span className="text-xs font-mono text-zinc-500 bg-white dark:bg-zinc-800 border border-zinc-200 dark:border-zinc-700 px-2 py-0.5 rounded-full shadow-sm">{count}</span>
                    </label>
                  );
                })}
                {typeStats.length === 0 && <div className="text-sm text-zinc-500 italic p-2">未找到实体类型。</div>}
              </div>
            )}
          </div>

          <div className="mt-auto border-t border-zinc-200 dark:border-zinc-800/50 bg-white/30 dark:bg-zinc-900/30 flex flex-col flex-1 min-h-0 rounded-xl">
            {/* ── 社区检测面板 ── */}
            <button
              onClick={() => setShowCommunityPanel(!showCommunityPanel)}
              className="flex items-center justify-between w-full p-3 text-sm text-violet-600 dark:text-violet-400 hover:text-violet-700 dark:hover:text-violet-300 transition-colors flex-shrink-0"
            >
              <div className="flex items-center gap-2">
                <PieChart className="w-4 h-4" />
                <span className="font-medium">研究社区</span>
                {communityLevels.length > 0 && (
                  <span className="text-xs bg-violet-100 dark:bg-violet-900/40 text-violet-700 dark:text-violet-300 px-1.5 py-0.5 rounded-full">
                    {communityLevels.reduce((sum, l) => sum + l.communities.length, 0)}
                  </span>
                )}
              </div>
              {showCommunityPanel ? <ChevronDown className="w-4 h-4" /> : <ChevronRight className="w-4 h-4" />}
            </button>

            {showCommunityPanel && (
              <div className="px-3 pb-2 space-y-1 max-h-64 overflow-y-auto custom-scrollbar">
                {communityLevels.length === 0 ? (
                  <p className="text-xs text-zinc-500 italic p-2">
                    暂无社区数据。构建索引后将自动检测研究社区。
                  </p>
                ) : (
                  communityLevels.map((level) => (
                    <div key={`level-${level.level}`} className="mb-2">
                      <div className="text-[10px] font-bold text-zinc-400 uppercase tracking-wider px-2 py-1">
                        Level {level.level}
                      </div>
                      {level.communities.slice(0, 10).map((comm) => (
                        <button
                          key={comm.community_id}
                          onClick={() => {
                            void loadCommunityReport(comm.community_id);
                          }}
                          className={`w-full text-left px-3 py-1.5 rounded-lg text-xs transition-colors flex items-center gap-2 ${
                            selectedCommunityId === comm.community_id
                              ? "bg-violet-50 dark:bg-violet-900/20 text-violet-700 dark:text-violet-300"
                              : "hover:bg-zinc-100 dark:hover:bg-zinc-800 text-zinc-600 dark:text-zinc-400"
                          }`}
                        >
                          <span className="w-1.5 h-1.5 rounded-full bg-violet-400 flex-shrink-0" />
                          <span className="truncate flex-1">
                            {comm.title || `Community ${comm.community_id}`}
                          </span>
                          <span className="text-[10px] text-zinc-400 flex-shrink-0">
                            {comm.member_count}
                          </span>
                        </button>
                      ))}
                    </div>
                  ))
                )}
              </div>
            )}

            <button
              onClick={() => setShowEntityList(!showEntityList)}
              className="flex items-center justify-between w-full p-3 text-sm text-zinc-600 dark:text-zinc-400 hover:text-blue-600 dark:hover:text-blue-400 transition-colors flex-shrink-0"
            >
              <div className="flex items-center gap-2">
                <List className="w-4 h-4" />
                <span className="font-medium">实体列表 ({entities.length})</span>
              </div>
            </button>
            
            {showEntityList && (
              <div className="space-y-2 overflow-y-auto p-3 pt-0 custom-scrollbar flex-1">
                {entities.filter(e => selectedCategories.includes(e.entity_type)).map((entity, index) => {
                  const typeIndex = typeStats.findIndex(t => t[0] === entity.entity_type);
                  const colors = ['#2563eb', '#7c3aed', '#059669', '#ea580c', '#db2777', '#0284c7'];
                  const color = colors[typeIndex % colors.length];
                  const isSelected = selectedEntity?.entity_id === entity.entity_id;
                  
                  return (
                    <div 
                      key={entity.entity_id}
                      onClick={() => void pickEntity(entity)}
                      className={`p-3 rounded-xl border cursor-pointer transition-all duration-300 group relative overflow-hidden flex flex-col ${
                        isSelected 
                          ? 'bg-blue-50 dark:bg-blue-900/20 border-blue-300 dark:border-blue-700/50 shadow-sm' 
                          : 'bg-white/50 dark:bg-zinc-800/50 border-zinc-200 dark:border-zinc-700 hover:border-blue-300 dark:hover:border-blue-600 shadow-sm hover:shadow'
                      }`}
                    >
                      {isSelected && (
                        <div className="absolute left-0 top-0 bottom-0 w-1 bg-blue-500"></div>
                      )}
                      <div className={`flex items-center gap-3 mb-1 ${isSelected ? 'pl-2' : ''}`}>
                        <span className="w-2 h-2 rounded-full flex-shrink-0 shadow-sm" style={{ backgroundColor: color }}></span>
                        <span className={`text-sm truncate ${
                          isSelected
                            ? 'text-blue-700 dark:text-blue-300 font-bold'
                            : 'text-zinc-800 dark:text-zinc-200 group-hover:text-blue-600 dark:group-hover:text-blue-400 transition-colors'
                        }`}>
                          {getEntityDisplayName(entity)}
                        </span>
                      </div>
                      <span className={`text-xs text-zinc-500 dark:text-zinc-400 truncate ${isSelected ? 'ml-7' : 'ml-5'}`}>
                        {entityTypeLabel(entity.entity_type)}
                      </span>
                    </div>
                  );
                })}
                {entities.length === 0 && (
                  <div className="text-sm text-zinc-500 italic p-2 text-center">暂无实体数据</div>
                )}
              </div>
            )}
          </div>
        </div>
      </aside>

      {/* Main Interactive Canvas Area */}
      <div className="flex-1 relative overflow-hidden" ref={containerRef}>
        <div className="absolute inset-0 z-10" key={`graph-canvas-${isPageVisible && !isLoading && filteredGraphData.nodes.length > 0 && dimensions.width > 0 ? "active" : "hidden"}`}>
          {isPageVisible && !isLoading && filteredGraphData.nodes.length > 0 && dimensions.width > 0 ? (
          <ForceGraph3D
            ref={fgRef}
            graphData={filteredGraphData}
            nodeId="entity_id"
            nodeLabel={(node: any) => (showLabels ? getEntityDisplayName(node) || "" : "")}
            nodeColor={(node: any) => {
              if (selectedEntity?.entity_id === node.entity_id) {
                return "#f59e0b";
              }
              return typeColorMap.get(node.entity_type) || "#94a3b8";
            }}
            nodeVal={(node: any) => {
              const base = nodeSize;
              return selectedEntity?.entity_id === node.entity_id ? base * 1.6 : base;
            }}
            nodeResolution={8}
            cooldownTicks={80}
            warmupTicks={20}
            d3AlphaDecay={0.06}
            d3VelocityDecay={0.35}
            onNodeClick={handleNodeClick}
            onNodeDrag={() => { isDragging.current = true; }}
            onNodeDragEnd={() => { setTimeout(() => { isDragging.current = false; }, 50); }}
            onNodeHover={(node) => { if (containerRef.current) containerRef.current.style.cursor = node ? "pointer" : "grab"; }}
            onEngineStop={() => fgRef.current?.zoomToFit(400, 40)}
            backgroundColor="rgba(0, 0, 0, 0)"
            width={dimensions.width}
            height={dimensions.height}
            linkColor={() => "rgba(100, 116, 139, 0.45)"}
            linkOpacity={0.7}
            linkWidth={linkWidth}
            linkDirectionalParticles={0}
            linkCurvature={0.15}
            enableNodeDrag={true}
            showNavInfo={false}
          />
          ) : !isLoading ? (
            <div className="absolute inset-0 flex items-center justify-center text-sm text-zinc-500">
              {filteredGraphData.nodes.length === 0 ? "当前筛选下没有可展示的节点" : ""}
            </div>
          ) : null}
        </div>

        {isLoading && (
          <div className="absolute inset-0 flex items-center justify-center z-20 pointer-events-none">
            <div className="text-sm text-blue-600 dark:text-blue-400 font-medium bg-white/80 dark:bg-zinc-900/80 backdrop-blur-xl px-6 py-3 rounded-full shadow-lg border border-white/50 dark:border-zinc-700 flex items-center gap-3">
              <div className="w-4 h-4 border-2 border-blue-500 border-t-transparent rounded-full animate-spin"></div>
              正在构建拓扑结构...
            </div>
          </div>
        )}

        {errorMessage && !isLoading && (
          <div className="absolute top-4 left-1/2 -translate-x-1/2 z-20 pointer-events-none">
            <div className="text-sm text-red-600 bg-white/80 dark:bg-zinc-900/80 backdrop-blur-xl px-6 py-3 rounded-full shadow-lg border border-red-200 dark:border-red-900/50">
              {errorMessage}
            </div>
          </div>
        )}

        {/* Controls Toolbar */}
        <div className="absolute bottom-8 left-1/2 -translate-x-1/2 bg-white/80 dark:bg-zinc-900/80 backdrop-blur-xl border border-white/50 dark:border-zinc-700/50 p-1.5 rounded-full flex gap-1 z-20 shadow-lg">
          <button onClick={() => fgRef.current?.zoom(fgRef.current.zoom() * 1.2, 400)} className="w-10 h-10 rounded-full flex items-center justify-center text-zinc-600 dark:text-zinc-300 hover:text-blue-600 hover:bg-blue-50 dark:hover:bg-zinc-800 transition-colors" title="放大">
            <ZoomIn className="w-5 h-5" />
          </button>
          <button onClick={() => fgRef.current?.zoom(fgRef.current.zoom() / 1.2, 400)} className="w-10 h-10 rounded-full flex items-center justify-center text-zinc-600 dark:text-zinc-300 hover:text-blue-600 hover:bg-blue-50 dark:hover:bg-zinc-800 transition-colors" title="缩小">
            <ZoomOut className="w-5 h-5" />
          </button>
          <div className="w-px h-6 bg-zinc-300 dark:bg-zinc-700 my-auto mx-1"></div>
          <button onClick={() => fgRef.current?.zoomToFit(400)} className="w-10 h-10 rounded-full flex items-center justify-center text-zinc-600 dark:text-zinc-300 hover:text-blue-600 hover:bg-blue-50 dark:hover:bg-zinc-800 transition-colors" title="重置视图">
            <Focus className="w-5 h-5" />
          </button>
        </div>

        {/* Detail Inspector Drawer (Right) */}
        <div className={`absolute right-0 top-0 bottom-0 w-96 bg-white/80 dark:bg-zinc-900/80 backdrop-blur-2xl border-l border-white/50 dark:border-zinc-800 shadow-[-10px_0_30px_rgb(0,0,0,0.05)] z-30 flex flex-col transform transition-transform duration-300 ${(selectedEntity || selectedCommunityReport) ? 'translate-x-0' : 'translate-x-full'}`}>
          {/* ── 社区报告面板 ── */}
          {selectedCommunityReport && !selectedEntity && (
            <>
              <div className="p-6 border-b border-zinc-200 dark:border-zinc-800 flex justify-between items-start bg-violet-50/50 dark:bg-violet-900/20">
                <div>
                  <div className="flex items-center gap-2 mb-2">
                    <span className="px-2 py-0.5 rounded text-[10px] font-bold uppercase tracking-wider bg-violet-100 text-violet-700 dark:bg-violet-900/30 dark:text-violet-400 border border-violet-200 dark:border-violet-800/50">
                      研究社区
                    </span>
                    <span className="px-2 py-0.5 rounded text-[10px] font-bold bg-amber-100 text-amber-700 dark:bg-amber-900/30 dark:text-amber-400">
                      Lv.{selectedCommunityReport.level}
                    </span>
                  </div>
                  <h3 className="text-xl font-bold text-zinc-800 dark:text-zinc-100 leading-tight break-words">
                    {selectedCommunityReport.title || `Community ${selectedCommunityReport.community_id}`}
                  </h3>
                  <p className="text-xs text-zinc-500 mt-1">
                    {selectedCommunityReport.member_count} 个实体
                    · 重要性 {selectedCommunityReport.rating}/10
                  </p>
                </div>
                <button
                  onClick={() => { setSelectedCommunityReport(null); setSelectedCommunityId(null); }}
                  className="text-zinc-400 hover:text-zinc-600 dark:hover:text-zinc-200 transition-colors bg-white dark:bg-zinc-800 rounded-full p-1.5 shadow-sm border border-zinc-200 dark:border-zinc-700"
                >
                  <X className="h-[18px] w-[18px]" aria-hidden="true" />
                </button>
              </div>

              <div className="flex-1 overflow-y-auto p-6 space-y-6 custom-scrollbar">
                <section>
                  <h4 className="text-xs font-bold text-zinc-500 dark:text-zinc-400 mb-3 uppercase tracking-widest border-b border-zinc-200 dark:border-zinc-800 pb-2 flex items-center gap-2">
                    <BrainCircuit className="w-4 h-4" /> 摘要
                  </h4>
                  <p className="text-sm text-zinc-700 dark:text-zinc-300 leading-relaxed bg-white/60 dark:bg-zinc-800/60 p-4 rounded-xl border border-zinc-200 dark:border-zinc-700">
                    {selectedCommunityReport.summary || "暂无摘要。"}
                  </p>
                </section>

                <section>
                  <h4 className="text-xs font-bold text-zinc-500 dark:text-zinc-400 mb-3 uppercase tracking-widest border-b border-zinc-200 dark:border-zinc-800 pb-2 flex items-center gap-2">
                    <FileText className="w-4 h-4" /> 重要性评估
                  </h4>
                  <div className="flex items-center gap-3 mb-2">
                    <div className="flex-1 bg-zinc-200 dark:bg-zinc-700 h-2 rounded-full overflow-hidden">
                      <div
                        className="h-full bg-violet-500 rounded-full transition-all"
                        style={{ width: `${selectedCommunityReport.rating * 10}%` }}
                      />
                    </div>
                    <span className="text-sm font-bold text-violet-600 dark:text-violet-400">
                      {selectedCommunityReport.rating}/10
                    </span>
                  </div>
                  <p className="text-xs text-zinc-500 italic">
                    {selectedCommunityReport.rating_explanation || ""}
                  </p>
                </section>

                {selectedCommunityReport.findings && selectedCommunityReport.findings.length > 0 && (
                  <section>
                    <h4 className="text-xs font-bold text-zinc-500 dark:text-zinc-400 mb-3 uppercase tracking-widest border-b border-zinc-200 dark:border-zinc-800 pb-2 flex items-center gap-2">
                      <PieChart className="w-4 h-4" /> 关键发现
                    </h4>
                    <div className="space-y-3">
                      {selectedCommunityReport.findings.map((finding, idx) => (
                        <div
                          key={idx}
                          className="bg-white/60 dark:bg-zinc-800/60 p-4 rounded-xl border border-zinc-200 dark:border-zinc-700"
                        >
                          <p className="text-sm font-medium text-zinc-800 dark:text-zinc-200 mb-1">
                            {finding.summary}
                          </p>
                          <p className="text-xs text-zinc-500 dark:text-zinc-400 leading-relaxed">
                            {finding.explanation}
                          </p>
                        </div>
                      ))}
                    </div>
                  </section>
                )}
              </div>
            </>
          )}

          {/* ── 实体详情面板 ── */}
          {selectedEntity && (
            <>
              <div className="p-6 border-b border-zinc-200 dark:border-zinc-800 flex justify-between items-start bg-white/50 dark:bg-zinc-800/50">
                <div>
                  <div className="flex items-center gap-2 mb-2">
                    <span className="px-2 py-0.5 rounded text-[10px] font-bold uppercase tracking-wider bg-blue-100 text-blue-700 dark:bg-blue-900/30 dark:text-blue-400 border border-blue-200 dark:border-blue-800/50">
                      {entityTypeLabel(selectedEntity.entity_type)}
                    </span>
                  </div>
                  <h3 className="text-xl font-bold text-zinc-800 dark:text-zinc-100 leading-tight break-words">{getEntityDisplayName(selectedEntity)}</h3>
                </div>
                <button onClick={() => setSelectedEntity(null)} className="text-zinc-400 hover:text-zinc-600 dark:hover:text-zinc-200 transition-colors bg-white dark:bg-zinc-800 rounded-full p-1.5 shadow-sm border border-zinc-200 dark:border-zinc-700">
                  <X className="h-[18px] w-[18px]" aria-hidden="true" />
                </button>
              </div>

              <div className="flex-1 overflow-y-auto p-6 space-y-8 custom-scrollbar">
                {selectedEntity.entity_type === "paper" && (
                  <section>
                    <h4 className="text-xs font-bold text-zinc-500 dark:text-zinc-400 mb-4 uppercase tracking-widest border-b border-zinc-200 dark:border-zinc-800 pb-2 flex items-center gap-2">
                      <BrainCircuit className="w-4 h-4" /> 主题概念
                    </h4>
                    {relatedTopics.length > 0 ? (
                      <div className="flex flex-wrap gap-2">
                        {relatedTopics.map((topic) => (
                          <button
                            key={topic.entity_id}
                            type="button"
                            onClick={() => void pickEntity(topic)}
                            className="px-3 py-1.5 text-sm rounded-lg border border-violet-200 bg-violet-50 text-violet-800 hover:bg-violet-100 transition-colors"
                          >
                            {getEntityDisplayName(topic)}
                          </button>
                        ))}
                      </div>
                    ) : (
                      <p className="text-sm text-zinc-500 italic bg-zinc-50 dark:bg-zinc-800/50 p-4 rounded-lg border border-zinc-100 dark:border-zinc-800">
                        暂无 has_topic 关联的概念节点。重建图谱后可在「正文知识」视图中查看。
                      </p>
                    )}
                  </section>
                )}

                {Object.keys(selectedEntity.properties || {}).length > 0 ? (
                  <section>
                    <h4 className="text-xs font-bold text-zinc-500 dark:text-zinc-400 mb-4 uppercase tracking-widest border-b border-zinc-200 dark:border-zinc-800 pb-2 flex items-center gap-2">
                      <BrainCircuit className="w-4 h-4" /> 属性
                    </h4>
                    <div className="space-y-3">
                      {Object.entries(selectedEntity.properties || {}).map(([key, value]) => (
                        <div key={key} className="flex flex-col py-1">
                          <span className="text-zinc-400 text-[10px] mb-1 uppercase tracking-wider">{key}</span>
                          <span className="text-zinc-800 dark:text-zinc-200 text-sm bg-white/60 dark:bg-zinc-800/60 p-2.5 rounded-lg border border-zinc-200 dark:border-zinc-700 shadow-sm break-words">{String(value)}</span>
                        </div>
                      ))}
                    </div>
                  </section>
                ) : (
                  <section>
                    <h4 className="text-xs font-bold text-zinc-500 dark:text-zinc-400 mb-4 uppercase tracking-widest border-b border-zinc-200 dark:border-zinc-800 pb-2 flex items-center gap-2">
                      <BrainCircuit className="w-4 h-4" /> 属性
                    </h4>
                    <p className="text-sm text-zinc-500 italic bg-zinc-50 dark:bg-zinc-800/50 p-4 rounded-lg border border-zinc-100 dark:border-zinc-800">没有可用的附加属性。</p>
                  </section>
                )}

                <section>
                  <h4 className="text-xs font-bold text-zinc-500 dark:text-zinc-400 mb-4 uppercase tracking-widest border-b border-zinc-200 dark:border-zinc-800 pb-2 flex items-center gap-2">
                    <FileText className="w-4 h-4" /> 来源证据
                  </h4>
                  <div className="space-y-2">
                    {selectedEntity.file_id ? (
                      <a href={getFileDownloadUrl(selectedEntity.file_id)} target="_blank" rel="noreferrer" className="block p-3.5 bg-white/60 dark:bg-zinc-800/60 rounded-xl border border-zinc-200 dark:border-zinc-700 hover:border-blue-400 dark:hover:border-blue-500 hover:shadow-md transition-all group cursor-pointer">
                        <div className="flex items-start gap-3">
                          <FileText className="text-zinc-400 group-hover:text-blue-500 mt-0.5 w-5 h-5 transition-colors" />
                          <div className="flex-1 min-w-0">
                            <p className="text-sm text-zinc-800 dark:text-zinc-200 font-medium truncate">{selectedEntity.file_id}</p>
                            <p className="text-xs text-blue-500 mt-1.5 flex items-center gap-1 font-medium">
                              打开源文档 <ArrowRight className="h-[14px] w-[14px]" aria-hidden="true" />
                            </p>
                          </div>
                        </div>
                      </a>
                    ) : (
                      <div className="p-5 bg-zinc-50 dark:bg-zinc-800/50 rounded-xl border border-zinc-200 dark:border-zinc-700 border-dashed text-center">
                        <Unlink2 className="mx-auto mb-2 h-6 w-6 text-zinc-400" aria-hidden="true" />
                        <p className="text-xs text-zinc-500">源文档未链接</p>
                      </div>
                    )}
                  </div>
                </section>
              </div>
            </>
          )}
        </div>
      </div>
    </div>
  );
};
