# Soh Website (`https://soh.elsoul.nl`)

Zero-dependency static website for **Soh** — built from `website/src/` and the official Hinomaru ruby brand assets in `assets/brand/`.

## Build

```bash
node website/build.mjs
```

Outputs pre-rendered static HTML, CSS, JS, brand visuals, `_headers`, `robots.txt`, and `sitemap.xml` into `website/dist/`.

## Local Preview

```bash
node website/build.mjs
python3 -m http.server 8788 --directory website/dist
```

## Deploy to Cloudflare Pages (`soh-elsoul-nl`)

```bash
node website/build.mjs
CLOUDFLARE_ACCOUNT_ID=<account_id> npx wrangler pages deploy website/dist --project-name=soh-elsoul-nl
```
