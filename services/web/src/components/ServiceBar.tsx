import { AGENT_API_URL, RECSYS_API_URL, fetchServiceHealth } from "../lib/api";
import { Icon } from "./Icon";

type Health = Awaited<ReturnType<typeof fetchServiceHealth>>;

export function ServiceBar({
  health,
  open,
  toggle,
}: {
  health: Health | null;
  open: boolean;
  toggle: () => void;
}) {
  return (
    <header className="topbar">
      <a className="brand" href="./" aria-label="RadarRFC workspace">
        Radar<span>RFC</span>
      </a>
      <div className="service-cluster" aria-label="Service health">
        {(["recsys", "agent"] as const).map((key) => {
          const online = health?.[key]?.status === "ok";
          const endpoint = key === "agent" ? AGENT_API_URL : RECSYS_API_URL;
          const port = new URL(endpoint).port;
          return (
            <span
              className="service"
              key={key}
              title={
                endpoint +
                (online ? " · Online" : health ? " · Offline" : " · Checking")
              }
            >
              <i
                className={
                  "dot " + (!health ? "neutral" : online ? "green" : "red")
                }
              />
              {key === "agent" ? "Agent" : "RecSys"}{" "}
              <code>{port && ":" + port}</code>
              <span className="sr-only">
                {!health ? "Checking" : online ? "Online" : "Offline"}
              </span>
            </span>
          );
        })}
        {health?.recsys && (
          <span className="model-info">
            <span title={health.recsys.champion_version}>
              Champion <code>{health.recsys.champion_version}</code>
            </span>
            <span title={health.recsys.challenger_version ?? "No challenger"}>
              Challenger{" "}
              <code>{health.recsys.challenger_version ?? "None"}</code>
            </span>
            <span className="update-count">
              <b>{health.recsys.bandit_updates}</b> bandit updates
            </span>
          </span>
        )}
      </div>
      <button
        className="inspector-toggle"
        onClick={toggle}
        aria-expanded={open}
        aria-controls="inspector"
      >
        <Icon name="panel" /> Inspector
      </button>
    </header>
  );
}
