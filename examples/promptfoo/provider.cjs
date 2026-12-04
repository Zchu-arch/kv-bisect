// A deterministic stand-in for an application that takes the first policy it sees.
module.exports = class RefundService {
  id() { return 'refund-service'; }
  async callApi(prompt) {
    const policies = [...prompt.matchAll(/returns within (\d+ days)/g)];
    const policy = process.env.REFUND_FIX === '1'
      ? policies.find(match => prompt.slice(0, match.index).endsWith('Current policy: '))
      : policies[0];
    return { output: policy ? policy[1] : '30 days' };
  }
};
