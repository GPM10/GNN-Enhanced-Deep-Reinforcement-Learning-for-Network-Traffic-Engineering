(() => {
  const data = window.CLOUD_EDGE_DATA;
  if (!data) {
    document.body.innerHTML = '<p class="panel">Dashboard data is missing. Run the trace exporter.</p>';
    return;
  }

  const positions = {
    far_edge_0: [90, 75], far_edge_1: [90, 205],
    far_edge_2: [90, 335], far_edge_3: [90, 465],
    edge_0: [330, 145], edge_1: [330, 395], cloud_0: [610, 270]
  };
  const methodKeys = Object.keys(data.traces);
  const state = { method: methodKeys.includes('centralized_ppo') ? 'centralized_ppo' : methodKeys[0], frame: 0, timer: null, selectedNode: null };
  const $ = (selector) => document.querySelector(selector);
  const svgNS = 'http://www.w3.org/2000/svg';
  const format = (value, digits = 2) => Number(value || 0).toFixed(digits);
  const percent = (value) => `${format((value || 0) * 100, 1)}%`;

  $('#dataset-meta').textContent = `${data.request_count} requests · seed ${data.seed}`;
  const methodSelect = $('#method-select');
  methodKeys.forEach((key) => {
    const option = document.createElement('option');
    option.value = key;
    option.textContent = data.traces[key].method;
    option.selected = key === state.method;
    methodSelect.appendChild(option);
  });

  document.querySelectorAll('.tab').forEach((tab) => tab.addEventListener('click', () => {
    document.querySelectorAll('.tab').forEach((item) => {
      const active = item === tab;
      item.classList.toggle('active', active);
      item.setAttribute('aria-selected', String(active));
    });
    document.querySelectorAll('.view').forEach((view) => {
      const active = view.id === `${tab.dataset.view}-view`;
      view.classList.toggle('active', active);
      view.hidden = !active;
    });
  }));

  methodSelect.addEventListener('change', () => {
    stop(); state.method = methodSelect.value; state.frame = 0; state.selectedNode = null; renderReplay();
  });
  $('#frame-slider').addEventListener('input', (event) => { stop(); state.frame = Number(event.target.value); renderReplay(); });
  $('#previous-frame').addEventListener('click', () => step(-1));
  $('#next-frame').addEventListener('click', () => step(1));
  $('#play-pause').addEventListener('click', () => state.timer ? stop() : play());
  $('#speed-select').addEventListener('change', () => { if (state.timer) { stop(); play(); } });

  function trace() { return data.traces[state.method]; }
  function frame() { return trace().frames[state.frame]; }
  function step(delta) {
    const last = trace().frames.length - 1;
    state.frame = Math.max(0, Math.min(last, state.frame + delta));
    renderReplay();
    if (state.frame === last) stop();
  }
  function play() {
    if (state.frame >= trace().frames.length - 1) state.frame = 0;
    $('#play-pause').textContent = 'Pause';
    state.timer = window.setInterval(() => step(1), Number($('#speed-select').value));
  }
  function stop() {
    if (state.timer) window.clearInterval(state.timer);
    state.timer = null;
    $('#play-pause').textContent = 'Play';
  }

  function utilizationClass(value) { return value >= 0.7 ? 'high' : value >= 0.35 ? 'medium' : 'low'; }
  function renderReplay() {
    const current = frame();
    const metrics = current.metrics;
    const last = trace().frames.length - 1;
    $('#frame-slider').max = last;
    $('#frame-slider').value = state.frame;
    $('#frame-label').textContent = `${state.frame} / ${last}`;
    $('#simulation-time').textContent = current.time;
    $('#metric-accepted').textContent = metrics.accepted;
    $('#metric-latency').textContent = format(metrics.average_latency);
    $('#metric-cpu').textContent = percent(metrics.average_cpu_utilization);
    $('#metric-link').textContent = percent(metrics.average_link_utilization);
    $('#active-count').textContent = current.active_services.length;
    renderTopology(current);
    renderInspector(current);
  }

  function svgElement(name, attrs = {}) {
    const element = document.createElementNS(svgNS, name);
    Object.entries(attrs).forEach(([key, value]) => element.setAttribute(key, value));
    return element;
  }

  function renderTopology(current) {
    const svg = $('#topology');
    svg.replaceChildren();
    current.links.forEach((link) => {
      const [x1, y1] = positions[link.source]; const [x2, y2] = positions[link.target];
      const util = link.load / link.capacity;
      const line = svgElement('line', { x1, y1, x2, y2, class: `network-link ${utilizationClass(util)}`, 'stroke-width': 3 + util * 14 });
      line.appendChild(svgElement('title'));
      line.firstChild.textContent = `${link.source} → ${link.target}: ${link.load}/${link.capacity}`;
      svg.appendChild(line);
    });
    const eventPath = current.event.path || [];
    for (let index = 0; index < eventPath.length - 1; index += 1) {
      const [x1, y1] = positions[eventPath[index]]; const [x2, y2] = positions[eventPath[index + 1]];
      svg.appendChild(svgElement('line', { x1, y1, x2, y2, class: 'path-link' }));
    }
    current.nodes.forEach((node) => {
      const [x, y] = positions[node.id];
      const cpu = node.cpu_used / node.cpu_capacity; const ram = node.ram_used / node.ram_capacity;
      const util = Math.max(cpu, ram); const radius = node.type === 'cloud' ? 45 : node.type === 'edge' ? 37 : 29;
      const group = svgElement('g');
      const request = current.event.request || current.current_request;
      if (request && request.source === node.id) group.appendChild(svgElement('circle', { cx: x, cy: y, r: radius + 9, class: 'source-ring' }));
      if (current.event.host === node.id) group.appendChild(svgElement('circle', { cx: x, cy: y, r: radius + 7, class: 'host-ring' }));
      group.appendChild(svgElement('circle', { cx: x, cy: y, r: radius, class: `node-circle ${utilizationClass(util)}` }));
      const hit = svgElement('circle', { cx: x, cy: y, r: radius + 10, class: 'node-hit', role: 'button', 'aria-label': `Inspect ${node.id}` });
      hit.addEventListener('click', () => { state.selectedNode = node.id; renderInspector(current); });
      group.appendChild(hit);
      const label = svgElement('text', { x, y: y + 4, class: 'node-label' }); label.textContent = node.id.replace('_', ' '); group.appendChild(label);
      const subtitle = svgElement('text', { x, y: y + radius + 20, class: 'node-subtitle' }); subtitle.textContent = `${Math.round(util * 100)}% used`; group.appendChild(subtitle);
      svg.appendChild(group);
    });
  }

  function renderInspector(current) {
    const event = current.event;
    const request = event.request || current.current_request;
    const decision = event.decision === 'reset' ? 'Ready for first request' : `${capitalize(event.decision)}${event.host ? ` → ${event.host}` : ''}`;
    $('#decision-title').textContent = decision;
    const requestRows = request ? [
      ['Service', request.service_type.toUpperCase()], ['Source', request.source],
      ['CPU / RAM', `${request.cpu_required} / ${request.ram_required}`],
      ['Bandwidth', request.bandwidth_required], ['Latency limit', format(request.max_latency)],
      ['Duration', request.duration], ['Reward', event.reward == null ? '—' : format(event.reward)]
    ] : [['Status', 'Episode complete']];
    renderDefinitionList($('#request-details'), requestRows);
    const selectedId = state.selectedNode || event.host || (request && request.source);
    const node = current.nodes.find((item) => item.id === selectedId);
    $('#selected-node-name').textContent = node ? node.id : 'Select a node';
    renderDefinitionList($('#node-details'), node ? [
      ['Type', node.type.replace('_', ' ')], ['CPU', `${node.cpu_used} / ${node.cpu_capacity}`],
      ['RAM', `${node.ram_used} / ${node.ram_capacity}`], ['Status', node.online ? 'Online' : 'Offline'],
      ['Hosted services', current.active_services.filter((service) => service.host === node.id).length]
    ] : []);
  }

  function renderDefinitionList(container, rows) {
    container.replaceChildren();
    rows.forEach(([term, value]) => {
      const dt = document.createElement('dt'); dt.textContent = term;
      const dd = document.createElement('dd'); dd.textContent = value;
      container.append(dt, dd);
    });
  }

  function capitalize(value) { return value ? value.charAt(0).toUpperCase() + value.slice(1) : 'Unknown'; }

  function renderComparison() {
    const summaries = $('#method-summaries'); summaries.replaceChildren();
    methodKeys.forEach((key) => {
      const traceItem = data.traces[key]; const summary = traceItem.summary;
      const card = document.createElement('article'); card.className = 'summary-card';
      card.innerHTML = `<span>Method</span><strong>${traceItem.method}</strong><div class="summary-inline"><b>${percent(summary.acceptance_rate)}</b><span>${format(summary.average_latency)} latency</span><span>${format(summary.total_reward)} reward</span></div>`;
      summaries.appendChild(card);
    });
    renderOutcomeChart(); renderPlacementChart(); renderComparisonTable();
  }

  function renderOutcomeChart() {
    const container = $('#outcome-chart'); container.replaceChildren();
    const configs = [
      ['Acceptance rate', 'acceptance_rate', 1, percent],
      ['Total reward', 'total_reward', Math.max(...methodKeys.map((key) => data.traces[key].summary.total_reward)), (v) => format(v, 1)],
      ['Average latency (lower is better)', 'average_latency', Math.max(...methodKeys.map((key) => data.traces[key].summary.average_latency)), (v) => format(v)]
    ];
    configs.forEach(([label, field, max, formatter]) => {
      const group = document.createElement('div'); group.className = 'metric-group';
      const title = document.createElement('div'); title.className = 'metric-group-title'; title.textContent = label; group.appendChild(title);
      methodKeys.forEach((key) => {
        const value = data.traces[key].summary[field];
        const row = document.createElement('div'); row.className = 'bar-row';
        row.innerHTML = `<span>${data.traces[key].method}</span><div class="bar-track"><div class="bar-fill" style="width:${Math.max(1, value / max * 100)}%"></div></div><b>${formatter(value)}</b>`;
        group.appendChild(row);
      });
      container.appendChild(group);
    });
  }

  function renderPlacementChart() {
    const container = $('#placement-chart'); container.replaceChildren();
    const nodes = Object.keys(data.traces[methodKeys[0]].summary.placement_counts);
    const max = Math.max(...methodKeys.flatMap((key) => Object.values(data.traces[key].summary.placement_counts)));
    nodes.forEach((node) => {
      const row = document.createElement('div'); row.className = 'placement-row';
      const label = document.createElement('span'); label.textContent = node;
      const bars = document.createElement('div'); bars.className = 'placement-bars';
      methodKeys.forEach((key) => {
        const value = data.traces[key].summary.placement_counts[node];
        const bar = document.createElement('div'); bar.className = 'placement-bar'; bar.style.height = `${Math.max(3, value / max * 100)}%`;
        bar.title = `${data.traces[key].method}: ${value}`; bars.appendChild(bar);
      });
      row.append(label, bars); container.appendChild(row);
    });
  }

  function renderComparisonTable() {
    const body = $('#comparison-table tbody'); body.replaceChildren();
    methodKeys.forEach((key) => {
      const summary = data.traces[key].summary; const row = document.createElement('tr');
      const values = [data.traces[key].method, percent(summary.acceptance_rate), format(summary.average_latency), format(summary.p95_latency), percent(summary.average_sla_margin), percent(summary.average_cpu_utilization), percent(summary.average_link_utilization)];
      values.forEach((value) => { const cell = document.createElement('td'); cell.textContent = value; row.appendChild(cell); });
      body.appendChild(row);
    });
  }

  renderReplay(); renderComparison();
})();
