// Run the web client's history renderer with just a message container.
const fs = require('fs');
const path = require('path');
const vm = require('vm');

function renderHistory(messages) {
  const cards = [];
  const container = { appendChild: el => cards.push(el) };
  const document = {
    addEventListener() {},
    getElementById: id => id === 'messages' ? container : null,
    createElement: () => ({ style: {}, addEventListener() {} }),
  };
  const src = fs.readFileSync(path.join(__dirname, '../public/js/chat.js'), 'utf8');
  const chat = vm.runInNewContext(src + '\nChat', {
    document, Markdown: { escapeHtml: s => s }, requestAnimationFrame() {},
  });
  chat.loadHistory(messages);
  return cards;
}

test('saved cards take precedence over matching tool output without hiding older tables', () => {
  const record = { role: 'display', display: 'artifact', path: '/artifacts/kit.html', title: 'Field kit', artifactType: 'html' };
  const result = name => `<tool_response name="data_view">View at: /artifacts/${name}.html</tool_response>`;
  const cards = renderHistory([
    record,
    { role: 'tool', content: result('kit') },
    { role: 'tool', content: result('legacy') },
  ]);
  expect(cards.map(c => c.className)).toEqual(['artifact-card', 'artifact-card']);
  expect(cards[0].innerHTML).toContain('Field kit');
  expect(cards[0].innerHTML).toContain('href="/artifacts/kit.html"');
  expect(cards[1].innerHTML).toContain('href="/artifacts/legacy.html"');
});
