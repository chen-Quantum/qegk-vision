// The source key is (task, seed, source). See scripts/build-qegk-cases.py.
const csv = 'https://github.com/chen-Quantum/qegk-vision/blob/39c995d01fc913f0340f8fd3dc552d71cce9fefb/outputs/controlled/predictions.csv'

function outcome(views, column) {
  let change = 0
  for (const row of views) {
    change += Number(row[column + 1] === row[1]) - Number(row[column] === row[1])
  }
  if (change) return change > 0 ? 'helped' : 'hurt'
  return views.some(row => row[column] !== row[column + 1]) ? 'swapped' : 'same'
}

function draw(canvas, pixels) {
  const ctx = canvas.getContext('2d')
  for (let i = 0; i < pixels.length; i++) {
    const v = parseInt(pixels[i], 16) * 17
    ctx.fillStyle = `rgb(${v},${v},${v})`
    ctx.fillRect(i % 8, Math.floor(i / 8), 1, 1)
  }
}

export async function browse(el) {
  const response = await fetch(new URL('./qegk-views.json', import.meta.url))
  if (!response.ok) throw new Error('Test images unavailable')
  const data = await response.json()
  const panel = document.createElement('section')
  panel.id = 'cases'
  panel.style.cssText = 'scroll-margin-top:110px;border-top:1px solid #b7cbc8;margin-top:24px;padding-top:20px'
  panel.innerHTML = `
    <h3 id="disagreements" style="scroll-margin-top:115px;font-size:1.35rem;font-weight:650">Which answers changed?</h3>
    <p style="margin:6px 0 16px">Inspect a test image and its predictions. Compare two kernels on the same input, or see what averaging does to a single kernel.</p>
    <div class="controls" style="display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,215px),1fr));gap:10px">
      <label>Task<select name="caseTask"><option value="shape">Shape</option><option value="orientation">Orientation</option></select></label>
      <label>Compare<select name="kernel"><option value="both">RBF vs Fidelity</option><option value="2">RBF</option><option value="4">Fidelity</option></select></label>
      <label data-pool>Averaging<select name="pool"><option value="1">With D₄</option><option value="0">Plain</option></select></label>
      <label style="min-width:0"><span data-filter>Predictions</span><select name="effect"></select></label>
    </div>
    <div data-compare style="margin-top:18px;padding:14px;background:white;border-radius:10px;border:1px solid #cedbd9">
      <div data-count aria-live="polite"></div>
      <div data-map aria-hidden="true" style="display:grid;grid-template-columns:repeat(40,1fr);gap:2px;margin:12px 0"></div>
      <small>Each row is a split. Orange means the kernels disagree on at least one view. The outlined cell is your source.</small>
    </div>
    <div class="controls" style="margin:16px 0;gap:10px">
      <button type="button" data-back aria-label="Previous source">←</button>
      <input style="flex:1;min-width:48px;width:0" type="range" min="1" aria-label="Source in selection">
      <button type="button" data-next aria-label="Next source">→</button>
    </div>
    <div aria-live="polite" aria-atomic="true" data-example></div>
    <p style="margin-top:14px;font-size:13px;color:#486071">Filters count sources across eight synthetic splits. The chart above always uses the full test set. These 8 × 8 thumbnails use 16 shades of gray for display only.
      <a style="text-decoration:underline;color:#11645d" href="${csv}">View recorded predictions</a></p>`
  const $ = selector => panel.querySelector(selector)
  const task = $('[name=caseTask]'), kernel = $('[name=kernel]'), effect = $('[name=effect]')
  const range = $('input'), pool = $('[name=pool]')
  const titles = {
    all: 'All sources', helped: 'More correct', hurt: 'Fewer correct', swapped: 'Tie · switched view',
    same: 'Same predictions', different: 'Disagree', agree: 'Agree',
  }
  let selected, sources, columns, names
  const comparing = () => kernel.value === 'both'
  const differs = views => views.some(v => v[columns[0]] !== v[columns[1]])

  function show() {
    const current = selected[Number(range.value) - 1]
    const [kind, seed, source, views] = current
    const labels = kind === 'shape' ? ['L', 'T'] : ['Horizontal', 'Vertical']
    const result = (value, truth) => value === truth
      ? `<strong style="color:#11645d">${labels[value]} ✓ Right</strong>`
      : `<strong style="color:#a03e19">${labels[value]} ✕ Wrong</strong>`
    if (comparing()) {
      const map = $('[data-map]')
      const last = map.querySelector('[data-current]')
      if (last) {
        last.removeAttribute('data-current')
        last.style.outline = ''
      }
      const cell = map.children[sources.indexOf(current)]
      cell.setAttribute('data-current', '')
      cell.style.outline = '2px solid #13283a'
    }
    const scores = columns.map(k => views.filter(v => v[k] === v[1]).length)
    const switched = scores[0] === scores[1] && differs(views)
    const scoreText = names.map((name, i) => name + ' ' + scores[i] + '/' + views.length).join(' · ')
    range.setAttribute('aria-valuetext', `${range.value} of ${selected.length}`)
    $('[data-example]').innerHTML = `
      <div style="display:flex;flex-wrap:wrap;gap:6px;justify-content:space-between;font-variant-numeric:tabular-nums">
        <strong>Source ${range.value} of ${selected.length}</strong><span>Seed ${seed} · ID ${source}</span>
      </div>
      <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,245px),1fr));gap:12px;margin-top:10px">
        ${views.map(row => `
          <div style="display:flex;flex-wrap:wrap;align-items:center;gap:10px;background:white;border:1px solid #cedbd9;border-radius:10px;padding:14px">
            <canvas width="8" height="8" role="img" aria-label="Test image: ${labels[row[1]]}" style="image-rendering:pixelated;width:clamp(56px,17vw,96px);height:auto;border-radius:4px"></canvas>
            <div><b>True label · ${labels[row[1]]}</b>
              ${columns.map((k, i) => `<div style="margin-top:4px">${names[i]} · ${result(row[k], row[1])}</div>`).join(' ')}
            </div>
          </div>`).join('')}
      </div>
      <p style="margin-top:10px">Correct views · ${scoreText}${switched ? '. Same score, opposite correct views.' : ''}</p>`
    panel.querySelectorAll('canvas').forEach((c, i) => draw(c, views[i][0]))
  }

  function summary(different) {
    const paired = task.value === 'orientation'
    const pooled = pool.value === '1'
    const detail = !pooled ? 'Each kernel sees the original view without averaging.'
      : paired ? 'Each kernel gives the same answer to both rotations, so each gets one right per pair. Near a numerical tie, the chosen label can vary across computers.'
      : 'The kernels agree even on the three shapes they both misclassify.'
    $('[data-count]').innerHTML = `<strong>${different} of ${sources.length} ${paired ? 'pairs' : 'shapes'} with different predictions</strong><br>${detail}`
    $('[data-map]').innerHTML = sources.map(([, , , views]) =>
      `<i style="height:clamp(5px,1vw,11px);border-radius:1px;background:${differs(views) ? '#b74e28' : '#cedbd9'}"></i>`
    ).join('')
  }

  function refresh(preferred, keepSource = false) {
    const previous = keepSource && selected[Number(range.value) - 1]
    sources = data.filter(row => row[0] === task.value)
    const both = comparing()
    $('[data-pool]').style.display = both ? '' : 'none'
    $('[data-compare]').hidden = !both
    $('[data-filter]').textContent = both ? 'Predictions' : 'Effect of D₄'
    const k = both ? null : Number(kernel.value)
    columns = both ? [2 + Number(pool.value), 4 + Number(pool.value)] : [k, k + 1]
    names = both ? ['RBF', 'Fidelity'] : ['Plain', 'With D₄']
    const groups = both ? { all: sources, different: [], agree: [] }
      : { all: sources, helped: [], hurt: [], swapped: [], same: [] }
    for (const row of sources) {
      const key = both ? (differs(row[3]) ? 'different' : 'agree') : outcome(row[3], k)
      groups[key].push(row)
    }
    if (both) summary(groups.different.length)
    effect.replaceChildren()
    for (const [key, rows] of Object.entries(groups)) {
      if (rows.length) effect.add(new Option(`${titles[key]} (${rows.length})`, key))
    }
    // Never silently replace the image during a model change.
    const matches = groups[preferred]
    effect.value = matches?.length && (!previous || matches.includes(previous)) ? preferred : 'all'
    selected = groups[effect.value]
    range.max = selected.length
    range.value = Math.max(1, selected.indexOf(previous) + 1)
    range.disabled = $('[data-back]').disabled = $('[data-next]').disabled = selected.length === 1
    show()
  }
  function step(delta) {
    range.value = (Number(range.value) - 1 + delta + selected.length) % selected.length + 1
    show()
  }
  $('[data-back]').onclick = () => step(-1)
  $('[data-next]').onclick = () => step(1)
  range.oninput = show
  kernel.onchange = () => refresh(effect.value, true)
  pool.onchange = () => refresh(effect.value, true)
  effect.onchange = () => refresh(effect.value)
  const tasks = el.querySelectorAll('[data-input="task"]')
  const sync = () => {
    task.selectedIndex = Number(el.querySelector('[data-input="task"][aria-pressed=true]').value)
    refresh(comparing() ? 'different' : task.value === 'shape' ? 'helped' : 'swapped')
  }
  tasks.forEach(button => button.addEventListener('click', sync))
  task.onchange = () => tasks[task.selectedIndex].click()
  el.append(panel)
  const link = document.createElement('a')
  link.href = '#cases'
  link.textContent = 'Browse test images and predictions ↓'
  link.style.cssText = 'display:inline-block;text-decoration:underline;color:#11645d;margin-bottom:16px'
  const compare = link.cloneNode()
  compare.href = '#disagreements'
  compare.textContent = 'See where RBF and Fidelity disagree ↓'
  compare.style.marginInlineEnd = '20px'
  el.prepend(compare, link)

  function openExamples() {
    const both = location.hash === '#disagreements'
    if (!both && location.hash !== '#cases') return
    kernel.value = both ? 'both' : '2'
    pool.value = '1'
    tasks[1].click()
    panel.scrollIntoView()
  }
  // Reopening the current fragment does not trigger a hashchange.
  for (const anchor of [compare, link]) {
    anchor.addEventListener('click', () => {
      if (location.hash === anchor.hash) openExamples()
    })
  }
  window.addEventListener('hashchange', openExamples)
  kernel.value = '2'
  sync()
  openExamples()
}
