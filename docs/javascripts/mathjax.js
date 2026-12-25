window.MathJax = {
  loader: {
    load: ["[tex]/boldsymbol"]
  },
  tex: {
    packages: {"[+]": ["boldsymbol"]},
    inlineMath: [["\\(", "\\)"]],
    displayMath: [["\\[", "\\]"]],
    processEscapes: true,
    processEnvironments: true
  },
  options: {
    ignoreHtmlClass: ".*|",
    processHtmlClass: "arithmatex|md-ellipsis"
  }
};

document$.subscribe(() => {
  if (window.MathJax && window.MathJax.typesetPromise) {
    if (window.MathJax.startup && window.MathJax.startup.output) {
      window.MathJax.startup.output.clearCache();
    }
    if (window.MathJax.typesetClear) {
      window.MathJax.typesetClear();
    }
    if (window.MathJax.texReset) {
      window.MathJax.texReset();
    }
    window.MathJax.typesetPromise();
  }
});
