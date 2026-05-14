/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{js,ts,jsx,tsx}'],
  darkMode: 'class',
  theme: {
    extend: {
      colors: {
        accent: {
          DEFAULT: '#d97706',
          light: '#f59e0b',
        },
      },
      typography: {
        DEFAULT: {
          css: {
            color: '#d4d4d8',
            a: { color: '#f59e0b' },
            code: { color: '#a5f3fc', backgroundColor: '#27272a' },
            'code::before': { content: '""' },
            'code::after': { content: '""' },
            pre: { backgroundColor: '#18181b' },
          },
        },
      },
    },
  },
  plugins: [require('@tailwindcss/typography')],
};
