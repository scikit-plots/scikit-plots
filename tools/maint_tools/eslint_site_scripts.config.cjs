// Errors in the scripts of the documentation sites, not style.
//
// An unknown name in a script is found only when a reader presses the button
// that runs the line. On 2026-12-22 five such names were found in the chat
// panel; one of them had kept "Stop" from stopping for three months.
//
//   pre-commit run site-scripts --all-files
//
// ESLint and `globals` are installed by pre-commit for this check only (see
// .pre-commit-config.yaml); no site and no package depends on them.
const globals = require("globals");

module.exports = [
  {
    files: ["**/*.js"],
    linterOptions: { reportUnusedDisableDirectives: "off" },
    languageOptions: {
      ecmaVersion: "latest",
      sourceType: "module",
      // FontAwesome comes from the theme, before custom-icons.js.
      globals: { ...globals.browser, FontAwesome: "readonly" },
    },
    rules: {
      "getter-return": "error",
      "no-class-assign": "error",
      "no-cond-assign": "error",
      "no-const-assign": "error",
      "no-dupe-args": "error",
      "no-dupe-else-if": "error",
      "no-dupe-keys": "error",
      "no-duplicate-case": "error",
      "no-func-assign": "error",
      "no-invalid-regexp": "error",
      "no-obj-calls": "error",
      "no-self-assign": "error",
      "no-undef": "error",
      "no-unreachable": "error",
      "no-unsafe-finally": "error",
      "no-unsafe-negation": "error",
      "use-isnan": "error",
      "valid-typeof": "error",
    },
  },
];
