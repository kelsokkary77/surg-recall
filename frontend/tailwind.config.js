/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{js,ts,jsx,tsx}"],
  theme: {
    extend: {
      colors: {
        bg: "#090d14",
        surface: "#111824",
        surfaceElevated: "#182233",
        borderSubtle: "#253248",
        accent: "#38bdf8",
        accentBright: "#7dd3fc"
      }
    }
  },
  plugins: []
};
