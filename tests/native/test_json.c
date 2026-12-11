/* Checks the JSON-constrained sampling checker on valid and invalid texts, and the
 * token mask. Build: clang -O2 -w test_json.c -o test_json */
#include "../../src/native/strata_native.c"

static int fails = 0;
static void check(const char* text, int want_ok, int want_done) {
    int64_t h = st_json_new(1);
    st_json_reset(h, -1, 0);
    int good = st_json_feed(h, text, (int)strlen(text));
    int done = good && st_json_done(h);
    if (good != want_ok || (good && done != want_done)) {
        printf("FAIL %-40s ok %d (want %d) done %d (want %d)\n", text, good, want_ok, done, want_done);
        fails++;
    }
    st_json_free(h);
}

/* {"name": string, "age": integer, "tags"?: [string] (1..2 items), "color"?: "red"|"green"|7} */
static int64_t schema_ctx(int n_vocab) {
    int64_t h = st_json_new(n_vocab);
    int root = st_json_node_new(h), name = st_json_node_new(h), age = st_json_node_new(h);
    int tags = st_json_node_new(h), tag = st_json_node_new(h), color = st_json_node_new(h);
    st_json_node_set(h, root, 1, -1, 0, -1);
    st_json_node_set(h, name, 4, -1, 0, -1);
    st_json_node_set(h, age, 16, -1, 0, -1);
    st_json_node_set(h, tag, 4, -1, 0, -1);
    st_json_node_set(h, tags, 2, tag, 1, 2);
    st_json_node_lit(h, color, "\"red\"", 5);
    st_json_node_lit(h, color, "\"green\"", 7);
    st_json_node_lit(h, color, "7", 1);
    st_json_node_lit(h, color, "75", 2);
    st_json_node_key(h, root, "\"name\"", 6, name, 1);
    st_json_node_key(h, root, "\"age\"", 5, age, 1);
    st_json_node_key(h, root, "\"tags\"", 6, tags, 0);
    st_json_node_key(h, root, "\"color\"", 7, color, 0);
    st_json_reset(h, root, 0);
    return h;
}
static void scheck(const char* text, int want_ok, int want_done) {
    int64_t h = schema_ctx(1);
    int good = st_json_feed(h, text, (int)strlen(text));
    int done = good && st_json_done(h);
    if (good != want_ok || (good && done != want_done)) {
        printf("FAIL schema %-50s ok %d (want %d) done %d (want %d)\n", text, good, want_ok, done, want_done);
        fails++;
    }
    st_json_free(h);
}
static void schema_checks(void) {
    scheck("{\"name\": \"Ella\", \"age\": 30}", 1, 1);
    scheck("{\"age\": 30, \"name\": \"Ella\"}", 1, 1);           /* any order */
    scheck("{\"name\": \"E\", \"age\": 3, \"tags\": [\"a\", \"b\"], \"color\": \"green\"}", 1, 1);
    scheck("{\"name\": \"E\", \"age\": 3, \"color\": 7}", 1, 1);
    scheck("{\"name\": \"E\", \"age\": 3, \"color\": 75}", 1, 1);
    scheck("{\"name\": \"E\", \"age\": 3, \"color\": 76}", 0, 0);   /* not in the enum */
    scheck("{\"name\": \"E\", \"age\": 3, \"color\": \"blue\"}", 0, 0);
    scheck("{\"name\": \"Ella\"}", 0, 0);                       /* age is required */
    scheck("{\"name\": \"Ella\"", 1, 0);
    scheck("{\"name\": 5}", 0, 0);                                /* wrong type */
    scheck("{\"name\": \"E\", \"age\": 3.5}", 0, 0);              /* integer */
    scheck("{\"name\": \"E\", \"age\": 3e2}", 0, 0);
    scheck("{\"nam\": \"E\"}", 0, 0);                             /* unknown key */
    scheck("{\"name\": \"E\", \"name\": \"F\"}", 0, 0);           /* a key twice */
    scheck("{\"name\": \"E\", \"age\": 3, \"tags\": []}", 0, 0);  /* minItems 1 */
    scheck("{\"name\": \"E\", \"age\": 3, \"tags\": [\"a\", \"b\", \"c\"]}", 0, 0);  /* maxItems 2 */
    scheck("{\"name\": \"E\", \"age\": 3, \"tags\": [1]}", 0, 0);
    scheck("{\"name\": \"E\", \"age\": 3, \"tags\": [\"a\"], \"color\": \"red\",", 0, 0);   /* no key left */
    scheck("[]", 0, 0);
    /* the mask follows the schema: after {"name": "E", "age": 3, only the two optional keys may start */
    {
        int64_t h = schema_ctx(8);
        const char* toks[] = { " \"", "\"tags", "\"color", "\"name", "\"zzz", "}", ",", "]" };
        st_json_set_token(h, 0, toks[0], 2);
        for (int i = 1; i < 8; i++) st_json_set_token(h, i, toks[i], (int)strlen(toks[i]));
        const char* pre = "{\"name\": \"E\", \"age\": 3, ";
        st_json_feed(h, pre, (int)strlen(pre));
        float lg[8] = {0};
        st_json_mask(h, lg, 8);
        const int want[] = { 1, 1, 1, 0, 0, 0, 0, 0 };   /* after the comma: a space or an unwritten key, never } */
        for (int i = 0; i < 8; i++) {
            if ((lg[i] > -1e29f) != want[i]) { printf("FAIL schema mask '%s'\n", toks[i]); fails++; }
        }
        st_json_free(h);
    }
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
        st_json_reset(t, -1, 1);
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
    st_json_reset(h, -1, 0);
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
    schema_checks();
    printf(fails ? "%d FAILED\n" : "all JSON checks passed\n", fails);
    return fails != 0;
}
