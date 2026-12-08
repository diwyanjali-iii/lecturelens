// Scan the Jinja templates when building the offline stylesheet and use the root class for dark mode.
module.exports = {
  darkMode: 'class',
  content: ['./src/lecturelens/templates/*.html'],
};
