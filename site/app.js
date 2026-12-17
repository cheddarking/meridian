(function () {
  const menuBtn = document.getElementById("menuBtn");
  const toc = document.getElementById("toc");
  const progressBar = document.getElementById("readProgress");

  if (menuBtn && toc) {
    menuBtn.addEventListener("click", function () {
      const isOpen = toc.classList.toggle("open");
      menuBtn.setAttribute("aria-expanded", isOpen ? "true" : "false");
    });

    toc.querySelectorAll("a").forEach(function (link) {
      link.addEventListener("click", function () {
        toc.classList.remove("open");
        menuBtn.setAttribute("aria-expanded", "false");
      });
    });
  }

  function updateProgress() {
    if (!progressBar) return;
    const docEl = document.documentElement;
    const scrollable = docEl.scrollHeight - window.innerHeight;
    if (scrollable <= 0) {
      progressBar.style.width = "0%";
      return;
    }
    const pct = Math.max(0, Math.min(100, (window.scrollY / scrollable) * 100));
    progressBar.style.width = pct.toFixed(1) + "%";
  }

  window.addEventListener("scroll", updateProgress, { passive: true });
  updateProgress();

  document.querySelectorAll(".code-wrap").forEach(function (wrap) {
    const pre = wrap.querySelector("pre");
    if (!pre) return;
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "copy-btn";
    btn.textContent = "Copy";
    btn.addEventListener("click", function () {
      const text = pre.textContent || "";
      if (navigator.clipboard && navigator.clipboard.writeText) {
        navigator.clipboard.writeText(text).then(function () {
          btn.textContent = "Copied";
          window.setTimeout(function () {
            btn.textContent = "Copy";
          }, 1500);
        });
      }
    });
    wrap.appendChild(btn);
  });

  const navLinks = Array.from(document.querySelectorAll("#toc a"));
  const sections = navLinks
    .map(function (a) {
      const id = (a.getAttribute("href") || "").replace("#", "");
      return id ? document.getElementById(id) : null;
    })
    .filter(Boolean);

  if ("IntersectionObserver" in window && sections.length > 0) {
    const observer = new IntersectionObserver(
      function (entries) {
        entries.forEach(function (entry) {
          if (!entry.isIntersecting) return;
          const activeId = "#" + entry.target.id;
          navLinks.forEach(function (link) {
            if (link.getAttribute("href") === activeId) {
              link.classList.add("active");
            } else {
              link.classList.remove("active");
            }
          });
        });
      },
      { rootMargin: "-15% 0px -70% 0px" }
    );
    sections.forEach(function (sec) {
      observer.observe(sec);
    });
  }
})();
