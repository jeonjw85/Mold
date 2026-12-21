interface MoldLogoProps {
  className?: string;
}

/**
 * Mold brand mark — two mirrored precision casting-die halves framing a central core
 * to form a stark architectural "M". Pure monochrome geometry, no gradients.
 */
export function MoldLogo({ className = "h-7 w-7" }: MoldLogoProps) {
  return (
    <svg
      viewBox="0 0 28 28"
      fill="none"
      xmlns="http://www.w3.org/2000/svg"
      className={className}
      aria-hidden="true"
    >
      {/* Matte machined housing */}
      <rect
        x="0.75"
        y="0.75"
        width="26.5"
        height="26.5"
        rx="6"
        fill="#1d201c"
        stroke="#3a4036"
        strokeWidth="1.25"
      />
      {/* Left die half */}
      <path
        d="M6.25 21.25V6.75H10.25L13.35 12.1V16.15L9.75 10.35V21.25H6.25Z"
        fill="#f1f0e8"
      />
      {/* Right die half */}
      <path
        d="M21.75 21.25V6.75H17.75L14.65 12.1V16.15L18.25 10.35V21.25H21.75Z"
        fill="#f1f0e8"
      />
      {/* Cast core block between the two die jaws */}
      <rect x="11.6" y="18" width="4.8" height="3.25" rx="0.5" fill="#a3a99e" />
    </svg>
  );
}
