# МКР: Python for Data Science — кейс `Метеослужба`
Модульна контрольна робота з курсу Python for Data Science.
## Завдання
1. Підключитися до MySQL у Docker-контейнері та зчитати таблицю `meteo.observations` (~11 800 рядків спостережень з 5 міст України за 2 роки).
2. Блок NumPy: побудувати apparent temperature, замінити фізичні викиди (±999) на NaN, обчислити mean/median/std вручну, знайти екстремуми температури.
3. Блок Pandas — очищення: видалити дублі, заповнити NaN вологості медіаною по місяцю в межах міста, прибрати фізичні викиди.
4. Блок Pandas — аналітика: середня температура та опади по містах, місячна динаміка, pivot місто × місяць, виявити аномальний місяць.
5. Блок Matplotlib: побудувати 4 графіки (line, bar, histogram, heatmap) та написати інтерпретацію у docstring.
## Технології
- Python 3.10+
- NumPy, Pandas, Matplotlib
- SQLAlchemy + mysql-connector-python
- MySQL 8.0 (у Docker-контейнері)
## Як запустити
Підняти контейнер з персональним датасетом:
```bash
docker pull asterindex/pfds-mkr-g2-07:latest
docker run -d -p 3306:3306 --name mkr asterindex/pfds-mkr-g2-07:latest
```
Встановити залежності:
```bash
pip install pandas numpy matplotlib sqlalchemy mysql-connector-python
```
Запустити рішення:
```bash
python solution.py
```
## Файли
- `solution.py` — розв'язок усіх 4 блоків + висновки у docstring наприкінці
- `plots/` — 4 PNG-графіки, які генерує `solution.py`
