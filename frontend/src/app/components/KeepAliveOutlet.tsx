import { createContext, Suspense, useContext, useEffect, useState } from "react";
import { matchPath, useLocation } from "react-router";
import { PAGE_ROUTES, type PageRouteDef } from "../routes";

export const PageVisibilityContext = createContext(true);

export function usePageVisible() {
  return useContext(PageVisibilityContext);
}

function isRouteActive(locationPath: string, route: PageRouteDef) {
  return matchPath({ path: route.matchPath, end: true }, locationPath) !== null;
}

function findActiveRoute(locationPath: string) {
  return PAGE_ROUTES.find((route) => isRouteActive(locationPath, route));
}

export function KeepAliveOutlet() {
  const location = useLocation();
  const [visited, setVisited] = useState<Set<string>>(() => {
    const active = findActiveRoute(location.pathname);
    return new Set(active ? [active.matchPath] : []);
  });

  useEffect(() => {
    const active = findActiveRoute(location.pathname);
    if (!active) return;

    setVisited((prev) => {
      if (prev.has(active.matchPath)) return prev;
      const next = new Set(prev);
      next.add(active.matchPath);
      return next;
    });
  }, [location.pathname]);

  return (
    <>
      {PAGE_ROUTES.map((route) => {
        const isActive = isRouteActive(location.pathname, route);
        const shouldMount = isActive || (route.persist && visited.has(route.matchPath));

        if (!shouldMount) return null;

        const Page = route.Component;

        return (
          <PageVisibilityContext.Provider key={route.matchPath} value={isActive}>
            <div
              className={isActive ? "block h-full min-h-0" : "hidden h-full min-h-0"}
              aria-hidden={!isActive}
            >
              <Suspense fallback={
                <div className="flex items-center justify-center h-full">
                  <div className="w-8 h-8 border-4 border-blue-500 border-t-transparent rounded-full animate-spin" />
                </div>
              }>
                <Page />
              </Suspense>
            </div>
          </PageVisibilityContext.Provider>
        );
      })}
    </>
  );
}
