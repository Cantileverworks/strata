/* Checks the JSON-constrained sampling checker on valid and invalid texts, and the
 * token mask. Build: clang -O2 -w test_json.c -o test_json */
#include "../../src/native/strata_native.c"

static int fails = 0;
static void check(const char* text, int want_ok, int want_done) {
    int64_t h = st_json_new(1);
    st_json_reset(h, 0);
    int good = st_json_feed(h, text, (int)strlen(text));
    int done = good && st_json_done(h);
    if (good != want_ok || (good && done != want_done)) {
        printf("FAIL %-40s ok %d (want %d) done %d (want %d)\n", text, good, want_ok, done, want_done);
        fails++;
    }
    st_json_free(h);
}

int main(void) {
    check("{}", 1, 1);
    check("  \n{ }", 0, 0);       /* nothing before the object */
    check("{ }", 1, 1);
    check("{\"a\": {\n    \"b\": [\n        1\n    ]\n}}", 1, 1);
    check("{\"a\":\n\t\t\t\t\t\t\t1}", 0, 0);   /* indentation past the depth */
    check("{\"a\": 1}", 1, 1);
    check("{\"a\": -0.5e+10, \"b\": [1, 2.25, true, false, null, \"x\\n\\u00e9\"]}", 1, 1);
    check("{\"a\": {\"b\": {\"c\": []}}}", 1, 1);
    check("{\"a\": 12", 1, 0);
    check("{\"a\": \"caf\xc3\xa9\"}", 1, 1);
    check("{\"a\":1}x", 0, 0);
    check("{\n  \"a\": 1\n}", 1, 1);
    check("\n\n{}", 0, 0);       /* a blank line */
    check("{\"a\": 1,\n\n\"b\": 2}", 0, 0);
    check("[1]", 0, 0);           /* the value must be an object */
    check("\"x\"", 0, 0);
    check("{a: 1}", 0, 0);
    check("{\"a\": 01}", 0, 0);
    check("{\"a\": 1.}", 0, 0);
    check("{\"a\": tru}", 0, 0);
    check("{\"a\": 1,}", 0, 0);
    check("{\"a\" 1}", 0, 0);
    check("{\"a\": [1 2]}", 0, 0);
    check("{\"a\": \"x\ny\"}", 0, 0);   /* raw newline inside a string */
    check("{\"a\": \"\\q\"}", 0, 0);
    check("{\"a\": [}", 0, 0);
    {   /* after <tool_call> a line break may come first */
        int64_t t = st_json_new(1);
        st_json_reset(t, 1);
        const char* x = "\n{\"name\": \"f\", \"arguments\": {}}";
        if (!st_json_feed(t, x, (int)strlen(x)) || !st_json_done(t)) { printf("FAIL lead_ws\n"); fails++; }
        st_json_free(t);
    }
    /* a run of whitespace past the cap */
    char ws[200] = "{";
    for (int i = 1; i < 100; i++) ws[i] = '\n';
    check(ws, 0, 0);

    /* the mask: after {"a": only value starts (and whitespace) remain */
    const char* toks[] = { "1", "}", "\"", " ", "tr", "x", ":", "{\"", "12}", "<|im_end|>" };
    int n = 10;
    int64_t h = st_json_new(n + 2);
    for (int i = 0; i < n; i++) if (i != 9) st_json_set_token(h, i, toks[i], (int)strlen(toks[i]));
    st_json_reset(h, 0);
    st_json_feed(h, "{\"a\":", 5);
    float lg[12] = {0};
    int left = st_json_mask(h, lg, 12);
    const int want[] = { 1, 0, 1, 1, 1, 0, 0, 1, 1, 0 };
    for (int i = 0; i < n; i++) {
        int allowed = lg[i] > -1e29f;
        if (allowed != want[i]) { printf("FAIL mask token '%s' allowed %d\n", toks[i], allowed); fails++; }
    }
    if (left != 6) { printf("FAIL mask left %d (want 6)\n", left); fails++; }
    st_json_free(h);
    printf(fails ? "%d FAILED\n" : "all JSON checks passed\n", fails);
    return fails != 0;
}
