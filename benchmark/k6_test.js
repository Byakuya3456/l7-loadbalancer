import http from 'k6/http';
import { check } from 'k6';

const BASE_URL = __ENV.BASE_URL || 'http://127.0.0.1:8080';
const DURATION = __ENV.DURATION || '20s';
const MODE = __ENV.MODE || 'ai';

export const options = {
    summaryTrendStats: ['avg', 'min', 'med', 'p(90)', 'p(95)', 'p(99)', 'max'],
    scenarios: MODE === 'rr'
        ? {
            rr_get: {
                executor: 'constant-vus',
                vus: 15,
                duration: DURATION,
                exec: 'testGet',
            },
            rr_post_varied: {
                executor: 'constant-vus',
                vus: 15,
                duration: DURATION,
                exec: 'testPostVaried',
            },
        }
        : {
            ai_routing_get: {
                executor: 'constant-vus',
                vus: 10,
                duration: DURATION,
                exec: 'testGet',
            },
            ai_routing_post_varied: {
                executor: 'constant-vus',
                vus: 10,
                duration: DURATION,
                exec: 'testPostVaried',
            },
            ai_waf_drop: {
                executor: 'constant-vus',
                vus: 10,
                duration: DURATION,
                exec: 'testDelete',
            },
        },
};

export function testGet() {
    const res = http.get(`${BASE_URL}/api/test`);
    check(res, { 'status is 200': (r) => r.status === 200 });
}

export function testPostVaried() {
    const isLarge = Math.random() > 0.5;
    const payloadSize = isLarge ? 40000 : 500;
    const randomString = 'A'.repeat(payloadSize);
    const payload = JSON.stringify({ data: randomString, size: isLarge ? 'large' : 'small' });

    const params = { headers: { 'Content-Type': 'application/json' } };
    const res = http.post(`${BASE_URL}/api/upload`, payload, params);
    check(res, { 'status is 200': (r) => r.status === 200 });
}

export function testDelete() {
    const res = http.del(`${BASE_URL}/api/resource/42`);
    check(res, { 'status is 403 (blocked)': (r) => r.status === 403 });
}
