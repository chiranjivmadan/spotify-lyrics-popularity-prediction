from pathlib import Path
from playwright.sync_api import sync_playwright
p=Path(__file__).resolve().parents[1]/'dashboard'
s=(p/'index.html').read_text()
s=s.replace('<link rel="stylesheet" href="assets/style.css">', f'<style>{(p/"assets/style.css").read_text()}</style>')
s=s.replace('<script defer src="data/aggregates.js"></script>', '').replace('<script defer src="assets/app.js"></script>', '')
s=s.replace('</body>',f'<script>{(p/"data/aggregates.js").read_text()}</script>\n<script>{(p/"assets/app.js").read_text()}</script>\n</body>')
with sync_playwright() as pw:
    browser=pw.chromium.launch(headless=True, args=['--no-sandbox','--disable-dev-shm-usage'])
    for w,h,name in [(1440,900,'desktop'),(1366,768,'laptop'),(390,844,'mobile')]:
        page=browser.new_page(viewport={'width':w,'height':h})
        errors=[];page.on('pageerror',lambda e: errors.append(str(e)))
        page.set_content(s,wait_until='load')
        def chk(condition,desc):
            if not condition: raise AssertionError(f'{name}: {desc}')
        chk(page.locator('.arena-row').count()==5,'arena rows')
        chk(page.locator('.micro-row').count()>=3,'microscope rows')
        # Verbal intuition
        page.locator('[data-bet="maybe"]').click()
        chk('nuance' in page.locator('#verdict-reveal').inner_text().lower(),'intuition reveal')
        # Feature family and bin selection
        page.locator('[data-feature="Sentiment"]').click()
        chk(page.locator('.micro-row').count()>=3,'sentiment rows')
        page.locator('.micro-row').nth(1).click()
        chk(len(page.locator('#micro-readout').inner_text())>30,'feature bin readout')
        # ranking vs decision metric
        page.locator('[data-metric="f1"]').click()
        chk('0.628' in page.locator('#arena-bars').inner_text(),'F1 all-positive score')
        page.locator('.arena-row').nth(2).click()
        chk(len(page.locator('#model-insight').inner_text())>30,'model explanation')
        page.locator('#challenge-button').click()
        chk(page.locator('#challenge-reveal').is_visible(),'challenge reveal')
        # threshold mixer
        page.locator('#threshold').fill('85')
        chk(page.locator('#dial-number').inner_text()=='0.85','threshold update')
        chk(page.locator('.gauge').count()==3,'threshold gauges')
        page.locator('#threshold').fill('25')
        chk(page.locator('#dial-number').inner_text()=='0.25','lower threshold update')
        # paradox
        page.locator('#shuffle-pattern').click()
        chk(page.locator('#redacted-a span').count()==14,'paradox reshuffle')
        # methodology disclosure
        page.locator('details.methods summary').click()
        chk(page.locator('details.methods').evaluate('(e)=>e.open'),'methodology expansion')
        # layout + errors
        dim=page.evaluate('({scroll:document.documentElement.scrollWidth,inner:window.innerWidth})')
        chk(dim['scroll']<=dim['inner']+1,'horizontal overflow')
        chk(not errors,f'JS errors: {errors}')
        print(f'{name}: 11 interaction groups PASS; JS errors: 0; horizontal overflow: none; width: {w}')
        page.close()
    browser.close()
