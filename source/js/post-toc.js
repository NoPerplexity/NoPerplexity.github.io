(function () {
  'use strict';

  function buildCleanHeadingFragment(heading) {
    var clone = heading.cloneNode(true);
    var anchors = clone.querySelectorAll('.headerlink');
    for (var i = 0; i < anchors.length; i++) {
      anchors[i].remove();
    }
    var nestedLinks = clone.querySelectorAll('a');
    for (var j = 0; j < nestedLinks.length; j++) {
      var a = nestedLinks[j];
      var parent = a.parentNode;
      if (!parent) continue;
      while (a.firstChild) {
        parent.insertBefore(a.firstChild, a);
      }
      parent.removeChild(a);
    }
    var text = (clone.textContent || '').replace(/\s+/g, ' ').trim();
    if (!text) return null;

    var frag = document.createDocumentFragment();
    while (clone.firstChild) {
      frag.appendChild(clone.firstChild);
    }
    return frag;
  }

  function ensureHeadingIds(headings) {
    var used = new Set();
    for (var i = 0; i < headings.length; i++) {
      var el = headings[i];
      var id = (el.getAttribute('id') || '').trim();
      if (!id || used.has(id)) {
        var base = id || 'section-' + (i + 1);
        var candidate = base;
        var suffix = 2;
        while (used.has(candidate) || (document.getElementById(candidate) && document.getElementById(candidate) !== el)) {
          candidate = base + '-' + suffix++;
        }
        el.id = candidate;
        id = candidate;
      }
      used.add(id);
    }
  }

  function initPostToc() {
    var outer = document.querySelector('#wrap > .outer');
    var main = document.getElementById('main');
    if (!outer || !main) return;

    // Only activate on single post pages, never on multi-article listing pages
    var articles = main.querySelectorAll('article.article-type-post');
    if (articles.length !== 1) return;

    var articleBody = articles[0].querySelector('.article-entry');
    if (!articleBody) return;

    var headings = Array.prototype.slice.call(articleBody.querySelectorAll('h2, h3'));
    if (headings.length === 0) return;

    ensureHeadingIds(headings);

    // Build semantic left TOC rail
    var rail = document.createElement('aside');
    rail.id = 'post-toc-rail';
    rail.className = 'post-toc-rail';

    var nav = document.createElement('nav');
    nav.id = 'post-toc';
    nav.className = 'post-toc';
    nav.setAttribute('aria-label', '文章目录');

    var header = document.createElement('div');
    header.className = 'post-toc-header';
    header.innerHTML =
      '<h3 class="post-toc-title">目录</h3>' +
      '<span class="post-toc-meta">' +
        '<span class="post-toc-progress-text" id="post-toc-progress-text">0%</span>' +
        '<button type="button" class="post-toc-close" aria-label="关闭目录">' +
          '<svg width="14" height="14" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" aria-hidden="true">' +
            '<path d="M3.5 3.5l9 9M12.5 3.5l-9 9"/>' +
          '</svg>' +
        '</button>' +
      '</span>';

    var card = document.createElement('div');
    card.className = 'post-toc-card';

    var progressTrack = document.createElement('div');
    progressTrack.className = 'post-toc-progress-track';
    progressTrack.setAttribute('aria-hidden', 'true');
    progressTrack.innerHTML = '<span class="post-toc-progress-bar" id="post-toc-progress-bar"></span>';

    var body = document.createElement('div');
    body.className = 'post-toc-body';

    var list = document.createElement('ol');
    list.className = 'post-toc-list';

    var links = [];
    var linkById = Object.create(null);

    for (var i = 0; i < headings.length; i++) {
      var heading = headings[i];
      var fragment = buildCleanHeadingFragment(heading);
      if (!fragment) continue;

      var item = document.createElement('li');
      item.className = 'post-toc-item ' + (heading.tagName.toLowerCase() === 'h3' ? 'is-h3' : 'is-h2');

      var link = document.createElement('a');
      link.className = 'post-toc-link';
      link.href = '#' + encodeURIComponent(heading.id);
      link.appendChild(fragment);
      link.dataset.targetId = heading.id;

      (function (targetHeading) {
        link.addEventListener('click', function (event) {
          event.preventDefault();
          closeDrawer();
          targetHeading.scrollIntoView({ behavior: 'smooth', block: 'start' });
          if (history.replaceState) {
            history.replaceState(null, '', '#' + encodeURIComponent(targetHeading.id));
          }
          setActive(targetHeading.id);
        });
      })(heading);

      item.appendChild(link);
      list.appendChild(item);
      links.push(link);
      linkById[heading.id] = link;
    }

    if (links.length === 0) return;

    body.appendChild(list);
    card.appendChild(progressTrack);
    card.appendChild(body);
    nav.appendChild(header);
    nav.appendChild(card);
    rail.appendChild(nav);

    outer.insertBefore(rail, outer.firstChild);
    outer.classList.add('has-post-toc');

    // Mobile / narrow-screen drawer controls
    var fab = document.createElement('button');
    fab.type = 'button';
    fab.className = 'post-toc-fab';
    fab.setAttribute('aria-label', '打开文章目录');
    fab.setAttribute('aria-expanded', 'false');
    fab.innerHTML =
      '<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" aria-hidden="true">' +
        '<path d="M2.5 4h11M2.5 8h8.5M2.5 12h10"/>' +
      '</svg>' +
      '<span>目录</span>';

    var backdrop = document.createElement('div');
    backdrop.className = 'post-toc-backdrop';
    backdrop.setAttribute('aria-hidden', 'true');

    outer.insertBefore(backdrop, rail);

    var wrap = document.getElementById('wrap');
    (wrap || document.body).appendChild(fab);

    var closeBtn = header.querySelector('.post-toc-close');

    function openDrawer() {
      document.body.classList.add('post-toc-drawer-open');
      fab.setAttribute('aria-expanded', 'true');
    }

    function closeDrawer() {
      document.body.classList.remove('post-toc-drawer-open');
      fab.setAttribute('aria-expanded', 'false');
    }

    fab.addEventListener('click', function () {
      if (document.body.classList.contains('post-toc-drawer-open')) {
        closeDrawer();
      } else {
        openDrawer();
      }
    });

    backdrop.addEventListener('click', closeDrawer);
    if (closeBtn) closeBtn.addEventListener('click', closeDrawer);

    document.addEventListener('keydown', function (event) {
      if (event.key === 'Escape' && document.body.classList.contains('post-toc-drawer-open')) {
        closeDrawer();
      }
    });

    // Scroll spy + reading progress
    var progressBar = document.getElementById('post-toc-progress-bar');
    var progressText = document.getElementById('post-toc-progress-text');
    var activeId = null;

    function scrollActiveLinkIntoView(link) {
      var containerTop = body.scrollTop;
      var containerHeight = body.clientHeight;
      if (containerHeight <= 0) return;

      if (link === links[0]) {
        if (containerTop > 0) {
          body.scrollTo({ top: 0, behavior: 'smooth' });
        }
        return;
      }

      var linkTop = link.offsetTop;
      var linkHeight = link.offsetHeight;
      var margin = 36;

      if (linkTop < containerTop + margin) {
        body.scrollTo({ top: Math.max(0, linkTop - margin), behavior: 'smooth' });
      } else if (linkTop + linkHeight > containerTop + containerHeight - margin) {
        body.scrollTo({
          top: linkTop + linkHeight - containerHeight + margin,
          behavior: 'smooth'
        });
      }
    }

    function setActive(id) {
      if (!id || id === activeId) return;
      if (activeId && linkById[activeId]) {
        linkById[activeId].classList.remove('is-active');
      }
      activeId = id;
      var nextLink = linkById[id];
      if (nextLink) {
        nextLink.classList.add('is-active');
        scrollActiveLinkIntoView(nextLink);
      }
    }

    function updateProgress() {
      var rect = articleBody.getBoundingClientRect();
      var total = Math.max(1, articleBody.offsetHeight - window.innerHeight * 0.65);
      var read = Math.min(total, Math.max(0, -rect.top + window.innerHeight * 0.2));
      var pct = Math.round((read / total) * 100);
      if (progressBar) progressBar.style.width = pct + '%';
      if (progressText) progressText.textContent = pct + '%';
    }

    function updateActiveHeading() {
      var offset = 110;
      var current = headings[0];

      for (var j = 0; j < headings.length; j++) {
        var top = headings[j].getBoundingClientRect().top;
        if (top <= offset) {
          current = headings[j];
        } else {
          break;
        }
      }

      // If scrolled to the very bottom of the page, highlight the last heading
      if (window.innerHeight + window.scrollY >= document.documentElement.scrollHeight - 4) {
        current = headings[headings.length - 1];
      }

      if (current) setActive(current.id);
    }

    var ticking = false;
    function onScroll() {
      if (ticking) return;
      ticking = true;
      window.requestAnimationFrame(function () {
        updateActiveHeading();
        updateProgress();
        ticking = false;
      });
    }

    window.addEventListener('scroll', onScroll, { passive: true });
    window.addEventListener('resize', onScroll, { passive: true });

    // Initial sync
    updateActiveHeading();
    updateProgress();
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', initPostToc);
  } else {
    initPostToc();
  }
})();
