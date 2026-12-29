import React from "react";

interface IconProps {
  className?: string;
}

export function ShuttlecockIcon({ className = "w-4 h-4" }: IconProps) {
  return (
    <svg
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth={1.8}
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
      className={className}
    >
      <path d="M9.5 16.5a3.5 3.5 0 0 0 5 0l1.2-1.2-6.4-6.4-1.2 1.2a3.5 3.5 0 0 0 0 5z" />
      <path d="M10.4 8.9 14.5 3l3 1.5-2.8 5.2" />
      <path d="M13.5 11.9 19.5 6.5l1.5 3-5.9 4.5" />
      <path d="M9.3 10.7 12.2 4" />
      <path d="M12.9 14.3 20 11.4" />
    </svg>
  );
}

export function RacketSmashIcon({ className = "w-4 h-4" }: IconProps) {
  return (
    <svg
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth={1.8}
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
      className={className}
    >
      <ellipse cx="14.5" cy="9.5" rx="5" ry="6.5" transform="rotate(45 14.5 9.5)" />
      <path d="m9.5 14.5-6 6" />
      <path d="M11 8.5h6" />
      <path d="M14.5 5v6" />
      <path d="M4 5l3 1.5" />
      <path d="M3 10l3.5.5" />
    </svg>
  );
}

export function BadmintonCourtIcon({ className = "w-4 h-4" }: IconProps) {
  return (
    <svg
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth={1.8}
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
      className={className}
    >
      <rect x="4" y="2.5" width="16" height="19" rx="1.5" />
      <path d="M4 12h16" strokeDasharray="2 2" />
      <path d="M4 8.5h16" />
      <path d="M4 15.5h16" />
      <path d="M12 2.5v6" />
      <path d="M12 15.5v6" />
    </svg>
  );
}

export function RallyExchangeIcon({ className = "w-4 h-4" }: IconProps) {
  return (
    <svg
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth={1.8}
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
      className={className}
    >
      <path d="M4 15c4-7 12-7 16 0" />
      <path d="m17.5 12 2.5 3-3.5.5" />
      <path d="M20 9c-4 7-12 7-16 0" />
      <path d="M6.5 12 4 9l3.5-.5" />
    </svg>
  );
}

export function FootworkIcon({ className = "w-4 h-4" }: IconProps) {
  return (
    <svg
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth={1.8}
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
      className={className}
    >
      <path d="M5 18c2.5-3.5 6-5.5 14-6" />
      <path d="m16 9 3 3-3 3" />
      <circle cx="6.5" cy="8.5" r="2.2" />
      <circle cx="13.5" cy="17.5" r="2.2" />
    </svg>
  );
}
