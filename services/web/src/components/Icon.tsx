const paths = {
  radar: (
    <>
      <path d="M20 12a8 8 0 1 1-8-8m4 8a4 4 0 1 1-4-4m0 4 8-8" />
      <circle cx="12" cy="12" r="1" />
    </>
  ),
  launch: (
    <>
      <path d="m4 6 6 6-6 6m8 0h8" />
    </>
  ),
  play: <path d="m7 4 13 8-13 8Z" fill="currentColor" stroke="none" />,
  panel: (
    <>
      <rect x="3" y="4" width="18" height="16" rx="2" />
      <path d="M15 4v16" />
    </>
  ),
  flow: (
    <>
      <circle cx="5" cy="6" r="2" />
      <circle cx="19" cy="6" r="2" />
      <circle cx="12" cy="18" r="2" />
      <path d="M7 6h10M5 8v2a4 4 0 0 0 4 4h3v2" />
    </>
  ),
  file: (
    <>
      <path d="M6 3h8l4 4v14H6zM14 3v5h4M9 12h6m-6 4h6" />
    </>
  ),
  layers: (
    <>
      <path d="m12 3 10 5-10 5L2 8zM3 12l9 5 9-5M3 16l9 5 9-5" />
    </>
  ),
  box: (
    <>
      <path d="m12 3 9 5v9l-9 5-9-5V8zM3 8l9 5 9-5m-9 5v9" />
    </>
  ),
  pulse: <path d="M1 12h5l3-8 5 16 3-8h6" />,
  check: <path d="m4 12 5 5L20 6" />,
  arrow: <path d="M5 12h14m-5-5 5 5-5 5" />,
  preset: (
    <>
      <path d="m4 12 7-8h8v8l-7 8z" />
      <circle cx="15.5" cy="7.5" r="1" />
    </>
  ),
  close: <path d="m6 6 12 12M18 6 6 18" />,
};
export function Icon({
  name,
  size = 16,
}: {
  name: keyof typeof paths;
  size?: number;
}) {
  return (
    <svg
      aria-hidden="true"
      width={size}
      height={size}
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.65"
      strokeLinecap="round"
      strokeLinejoin="round"
    >
      {paths[name]}
    </svg>
  );
}
