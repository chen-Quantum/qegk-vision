// Public results are transcribed from the linked study files. The small models
// below are stand-alone teaching examples. No training or remote calls occur.
const ink = '#13283a',
  teal = '#157568',
  rust = '#b74e28',
  violet = '#6355a6'
const grid = '#cedbd9',
  muted = '#486071'
const seq = (n, fn) => Array.from({ length: n }, (_, i) => fn(i))
const percent = (x) => (100 * x).toFixed(2) + '%'
const line = (x, y, u, v, c = grid, w = 1, dash = '') =>
  `<line x1="${x}" y1="${y}" x2="${u}" y2="${v}" stroke="${c}" stroke-width="${w}" stroke-dasharray="${dash || 'none'}"/>`
const box = (x, y, w, h, c, r = 3) =>
  `<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="${r}" fill="${c}"/>`
const label = (x, y, text, color = ink, anchor = 'start', size = 13, weight = 550) =>
  `<text x="${x}" y="${y}" text-anchor="${anchor}" fill="${color}" font-size="${size}" font-weight="${weight}">${text}</text>`
const dot = (x, y, c, r = 4) =>
  `<circle cx="${x}" cy="${y}" r="${r}" fill="${c}" stroke="#fff" stroke-width="1.5"/>`
const path = (xy, c, dash = '') =>
  `<polyline points="${xy.map((p) => p.join(',')).join(' ')}" fill="none" stroke="${c}" stroke-width="2.6" stroke-linejoin="round" stroke-linecap="round" stroke-dasharray="${dash || 'none'}"/>`
const slider = (id, text, min, max, step, value) =>
  `<label style="flex:1 1 194px;min-width:0;max-width:375px"><span style="display:flex;justify-content:space-between;gap:8px">${text}<output data-value="${id}"></output></span><input aria-label="${text}" type="range" data-input="${id}" min="${min}" max="${max}" step="${step}" value="${value}" style="width:100%;accent-color:${teal}"></label>`
const buttons = (id, name, choices) =>
  `<div role="group" aria-label="${name}" style="display:flex;gap:6px;align-items:center;flex-wrap:wrap">${choices.map((c, i) => `<button type="button" data-input="${id}" value="${i}" aria-pressed="${!i}">${c}</button>`).join('')}</div>`

function plot(el, controls, draw, foot = '') {
  el.innerHTML = `<div class="controls" style="align-items:center">${controls}</div>
    <div style="margin:20px 0 12px;width:100%" data-figure></div>
    <div class="readout" aria-live="polite" aria-atomic="true"></div>${foot}`
  const host = el.querySelector('[data-figure]')
  const input = (key) =>
    +el.querySelector(`[data-input="${key}"]:is(input,[aria-pressed="true"])`).value
  const output = (key, value) => {
    el.querySelector(`[data-value="${key}"]`).textContent = value
  }
  let width
  function paint() {
    width = host.clientWidth
    const w = Math.max(260, width)
    const [height, graphic, summary, alt] = draw(w, input, output)
    host.innerHTML = `<svg class="plot" viewBox="0 0 ${w} ${height}" style="display:block;width:100%;font-variant-numeric:tabular-nums" role="img" aria-label="${alt}">${graphic}</svg>`
    el.querySelector('.readout').innerHTML = summary
  }
  el.querySelectorAll('button[data-input]').forEach((b) =>
    b.addEventListener('click', () => {
      b.parentNode
        .querySelectorAll('button')
        .forEach((btn) => btn.setAttribute('aria-pressed', String(btn === b)))
      paint()
    }),
  )
  el.querySelectorAll('input[data-input]').forEach((r) => r.addEventListener('input', paint))
  paint()
  new ResizeObserver(() => {
    if (width !== host.clientWidth) paint()
  }).observe(host)
}

function vision(el) {
  // Shape has 320 held-out images, orientation has 320 pairs.
  const counts = [
    [254, 317, 259, 317],
    [533, 320, 531, 320],
  ]
  plot(
    el,
    buttons('task', 'Prediction task', ['Shape', 'Orientation']) +
      buttons('glyph', 'Example input', ['L', 'T']) +
      '<button type="button" data-explain aria-expanded="false">Explain this task</button>',
    (w, get) => {
      const axis = get('task'),
        second = get('glyph'),
        n = axis ? 640 : 320
      const scores = counts[axis].map((x) => x / n)
      const names = axis ? ['Horizontal', 'Vertical'] : ['L', 'T']
      el.querySelectorAll('[data-input="glyph"]').forEach((b, i) => {
        b.textContent = names[i]
      })
      const name = axis ? (second ? 'vertical' : 'horizontal') : second ? 'T' : 'L'
      const rows = w < 445 ? 2 : 1,
        cols = 8 / rows
      const size = Math.min((w - 7 * (cols - 1)) / cols, 73),
        step = w / cols
      const origin = rows * (size + 8) + 42
      const icon = axis ? (second ? 'M0 -13 V13' : 'M-13 0 H13') : second ? 'M-12 -12 H12 M0 -12 V12' : 'M-10 -12 V12 H10'
      let svg =
        label(0, 14, `D₄ orbit of ${name === 'L' ? 'an' : 'a'} ${name}${axis ? ' bar' : ''}`) +
        label(w, 14, '8 views', muted, 'end')
      for (let i = 0; i < 8; i++) {
        const x = step * ((i % cols) + 0.5),
          y = 29 + Math.floor(i / cols) * (size + 8) + size / 2
        const c = axis && (i + second) % 2 ? rust : teal
        svg +=
          box(x - size / 2, y - size / 2, size, size, c === teal ? '#e0efe9' : '#f9e7dc', 6) +
          `<path d="${icon}" transform="translate(${x} ${y}) scale(${size / 50}) rotate(${90 * (i % 4)}) scale(${i > 3 ? -1 : 1} 1)" fill="none" stroke="${c}" stroke-width="6" stroke-linecap="square"/>`
      }
      svg += label(0, origin + 12, 'Test accuracy') + label(w, origin + 12, `n = ${n}`, muted, 'end')
      const left = w < 440 ? 96 : 116,
        inner = w - left - 65
      ;['RBF', 'RBF + D₄', 'Fidelity', 'Fidelity + D₄'].forEach((name, i) => {
        const y = origin + 29 + i * 33
        const color = i % 2 ? (axis ? rust : teal) : '#566f83'
        svg +=
          label(0, y + 13, name, ink, 'start', w < 440 ? 12 : 13) +
          box(left, y, inner, 17, '#dee5e6') +
          box(left, y, inner * scores[i], 17, color) +
          label(w, y + 13, percent(scores[i]), color, 'end', 13, 700)
      })
      return [
        origin + 159,
        svg,
        axis
          ? 'A quarter turn swaps the labels. Every D₄-invariant classifier must give both members of a pair the same prediction. It gets <strong>one out of two</strong> right.'
          : 'Every view keeps its shape label. Both pooled kernels correctly classified <strong>317 of 320</strong> held-out images across eight synthetic splits. Changing the example changes only the drawing.',
        `Eight views of the selected ${name} example. RBF accuracy changes from ${percent(scores[0])} to ${percent(scores[1])} and fidelity from ${percent(scores[2])} to ${percent(scores[3])} with pooling.`,
      ]
    },
  )
  const explain = el.querySelector('[data-explain]')
  const explanation = document.createElement('div')
  explanation.id = 'qegk-explanation'
  explanation.hidden = true
  explanation.style.cssText = 'margin-top:14px;padding:14px;border:1px solid #cedbd9;border-radius:10px;background:#f8fbfa;line-height:1.55'
  explanation.setAttribute('aria-live', 'polite')
  el.querySelector('.controls').insertAdjacentElement('afterend', explanation)
  const selectedTask = () => +el.querySelector('[data-input="task"][aria-pressed="true"]').value
  const syncExplanation = () => {
    explain.textContent = selectedTask() ? 'Explain the 50% ceiling' : 'Explain what D₄ preserves'
    explain.setAttribute('aria-expanded', 'false')
    explanation.hidden = true
  }
  explain.setAttribute('aria-controls', explanation.id)
  explain.onclick = () => {
    const orientation = selectedTask()
    explain.setAttribute('aria-expanded', 'true')
    explanation.hidden = false
    explanation.innerHTML = orientation
      ? '<strong>Why 50% is forced here.</strong> The horizontal bar and its quarter-turn are one source with opposite labels. D₄ pooling makes the classifier see them as the same input, so it must emit one prediction for both. One view is therefore right and the other is wrong. This is a symmetry limit, not evidence of a quantum advantage.'
      : '<strong>Why shape survives.</strong> An L remains an L and a T remains a T under all eight D₄ views. Pooling removes the pose while keeping the class label, so it can improve robustness without forcing the answer to 50%.'
  }
  el.querySelectorAll('[data-input="task"]').forEach((button) => button.addEventListener('click', syncExplanation))
  syncExplanation()
  // Keep the main plot usable even when the optional image file is unavailable.
  import('./qegk-cases.js').then(module => module.browse(el)).catch(console.warn)
}

export const labs = { 'qegk-vision': vision }
