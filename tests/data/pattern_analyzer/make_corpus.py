"""Write corpus.txt: one input per line, UTF-8 hex-encoded, so that
newlines, tabs and odd code points survive the round trip unchanged."""

import sys

CORPUS = [
    "www.Example.com",
    "WWW.EXAMPLE.COM",
    "https://www.Example.com:8443/Path/To/File.html?Query=Value&x=1#Frag",
    "http://user:pass@host.example.org/a%20b/c+d",
    "ftp://ftp.example.net/pub/README.txt",
    "/var/log/nginx/access.log",
    "C:\\Program Files\\App\\bin\\app.exe",
    "../../etc/passwd",
    "john.doe+tag@Mail.Example.co.uk",
    "first_last@example.com",
    "foo_bar_baz",
    "__init__.py",
    "192.168.0.1",
    "10.0.0.255:8080",
    "2001:db8::ff00:42:8329",
    "[fe80::1%eth0]:443",
    "a..b",
    "...leading.and.trailing...",
    ".",
    "",
    "   ",
    "\t\n\r",
    "single",
    "MiXeD.CaSe-Host_Name",
    "host-name-with-dashes.example",
    "xn--bcher-kva.example",
    "bücher.example",
    "Café.example",
    "cafe\u0301.example",
    "İstanbul.example",
    "STRASSE.straße",
    "ΣΊΣΥΦΟΣ.example",
    "Ꮯherokee",
    "\u212a.kelvin",
    "ﬁle.example",
    "東京.例え.jp",
    "مثال.إختبار",
    "٣١٢.digits",
    "𝔘𝔫𝔦𝔠𝔬𝔡𝔢.math",
    "emoji😀host.example",
    "zero\u200bwidth.space",
    "nbsp\u00a0sep",
    "em\u2003space",
    "line\u2028sep.para\u2029sep",
    "next\u0085line",
    "a,b , c,,d",
    "key=value; other=thing",
    "trace-id:4bf92f3577b34da6a3ce929d0e0e4736",
    "GET /api/v1/users?id=42 HTTP/1.1",
    "user@[192.168.1.1]",
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36",
    "x" * 300 + ".long",
    "a-b_c.d/e\\f:g@h",
    "123abc456",
    "ABC123def",
    "\u00c0\u00c9\u00ce\u00d5\u00dc.upper",
]

def main(out):
    with open(out, "w", encoding="ascii") as f:
        for s in CORPUS:
            f.write(s.encode("utf-8").hex() + "\n")
    print(len(CORPUS), "inputs")

if __name__ == "__main__":
    main(sys.argv[1])
