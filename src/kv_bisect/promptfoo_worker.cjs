// Run the project's installed Promptfoo. Return grades and the evaluated output for local diagnosis.
const { createRequire } = require('node:module');
const { join } = require('node:path');
const { createInterface } = require('node:readline');
const { existsSync } = require('node:fs');

function graderError(c) {
  return c.metadata?.graderError || c.metadata?.gradingError || c.metadata?.gradingIncomplete ||
    (c.pass === false && /^(Custom function threw error:|(?:Python|Ruby) code execution failed:|Could not perform remote grading:)/.test(c.reason || '')) ||
    c.componentResults?.some(graderError);
}

async function main() {
  const project = createRequire(join(process.cwd(), 'package.json'));
  if (existsSync('.env') && typeof process.loadEnvFile === 'function') process.loadEnvFile('.env');
  const { evaluate } = project('promptfoo');
  for await (const line of createInterface({ input: process.stdin, crlfDelay: Infinity })) {
    try {
      const suite = JSON.parse(line);
      const evaluation = await evaluate(suite, {
        ...suite.evaluateOptions, cache: false, repeat: 1, maxConcurrency: 1, showProgressBar: false,
      });
      const { results } = await evaluation.toEvaluateSummary();
      if (results.length !== 1) throw Error('Expected one prompt, provider and variable combination.');
      const [r] = results;
      const components = r.gradingResult?.componentResults || [];
      if (r.response?.error || r.failureReason === 2 || !components.length ||
          components.some(graderError)) {
        throw Error(r.response?.error || r.error || 'Promptfoo returned no completed assertion grades.');
      }
      respond({ success: r.success, provider: r.provider, prompt: r.prompt, vars: r.vars, output: r.response?.output,
        components: components.map(c => ({ pass: c.pass, assertion: c.assertion })) });
    } catch (err) {
      respond({ error: String(err.message || err) });
    }
  }
}

function respond(data) {
  process.stdout.write('\n' + process.argv[2] + JSON.stringify(data) + '\n');
}
main().then(() => process.exit(0)).catch(err => { respond({ error: String(err.message || err) }); process.exitCode = 2; });
