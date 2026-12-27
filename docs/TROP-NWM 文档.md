# TROP-NWM 文档

## 概述

TROP-NWM 从三维数值天气模式（NWM）数据计算天顶对流层延迟（ZTD）。输入气象数据可从 [ECMWF Climate Data Store](https://cds.climate.copernicus.eu/) 获取。输入文件须包含：

- **温度**（`t`，K）
- **位势**（`z`，m^2/s^2）
- **比湿**（`q`，kg/kg）

数据需位于气压层上，包含纬度、经度和时间维度。

以下两个地面变量可选，用于提高精度，气压层较少时作用最明显（详见[整层水汽总量约束](#整层水汽总量约束)）：

- **地面气压**（`sp`，Pa）
- **整层水汽总量**（`tcwv`，kg/m^2；NCEP 产品中为 `pwat`）

这两个变量是单层数据，不属于气压层数据。ECMWF 公开数据和 GFS 的完整文件中已经包含。ERA5 需从“ERA5 hourly data on single levels”数据集下载，用 `surface_path` 传入。

支持 NetCDF 和 GRIB 文件。GRIB 文件可以同时包含全部变量、气压层和集合成员，其他变量会被忽略。读取 GRIB 需要安装 `cfgrib`。

---

## ZTDNWMGenerator

### 构造函数

```python
ZTDNWMGenerator(
    nwm_path,
    location=None,
    egm_type="egm96-5",
    vertical_level="pressure_level",
    n_jobs=-1,
    batch_size=100_000,
    horizontal_interpolation_method="linear",
    resample_h=(None, None, 50),
    interp_to_site=True,
    refractive_index_constants="aparicio2026",
    progress_mode="rich",
    time_batch_size=None,
    resample_p="auto",
    integration_method="auto",
    surface_path=None,
    constrain_tcwv="auto",
)
```

### 参数

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `nwm_path` | str / Path | 必需 | NWM 气象数据文件路径 |
| `location` | DataFrame | `None` | 站点坐标，包含 `lat`、`lon`、`alt`、`site` 列。为 `None` 时在 NWM 原始网格上计算 |
| `egm_type` | str | `"egm96-5"` | 大地水准面模型：`"egm96-5"` 或 `"egm2008-1"` |
| `vertical_level` | str | `"pressure_level"` | 垂直坐标类型（详见[数值积分与边界条件](#数值积分与边界条件)） |
| `n_jobs` | int | `-1` | 并行核心数，`-1` 使用全部 CPU |
| `batch_size` | int | `100_000` | 向量化/并行计算切换阈值 |
| `horizontal_interpolation_method` | str | `"linear"` | 水平插值方法，传递给 `scipy.interpolate.RegularGridInterpolator` |
| `resample_h` | tuple | `(None, None, 50)` | 高度重采样参数 `(h_min, h_max, interval)`，单位米。`None` 自动确定 |
| `interp_to_site` | bool | `True` | `True`：输出站点 ZTD；`False`：输出完整垂直剖面 |
| `refractive_index_constants` | tuple / str | `"aparicio2026"` | 折射率公式：`"aparicio2026"`、`"rueger2002"` 或自定义常数 `(k1, k2, k3)`（见[大气折射率](#大气折射率)） |
| `progress_mode` | str | `"rich"` | 进度显示模式：`"rich"`（进度条）或 `"simple"`（日志输出） |
| `time_batch_size` | int / None | `None` | 设置后按此大小分批处理时间维度，降低内存峰值 |
| `resample_p` | float / str / None | `"auto"` | 在原始气压层之间插入层后， $\ln p$ 的最大间隔；0.05 约对应气压相差 5%、高度相差 400 m。`None`：只用原始气压层 |
| `integration_method` | str | `"auto"` | `"simpson"`：对高度积分；`"pressure"`：对气压积分（详见[数值积分与边界条件](#数值积分与边界条件)） |
| `surface_path` | str / Path | `None` | 含 `sp` 和 `tcwv` 的文件路径，网格、时间和成员须与 `nwm_path` 一致。`nwm_path` 已包含这两个变量时不需要 |
| `constrain_tcwv` | bool / str | `"auto"` | `True`：调整原始气压层之间的比湿，使整层水汽总量等于 `tcwv` |

### 自动选项

取值为 `"auto"` 的选项根据数据集的气压层和变量自动确定，实际采用的选项会写入日志。

| 数据集 | `integration_method` | `constrain_tcwv` | `resample_p` |
|--------|----------------------|------------------|--------------|
| 有 `sp` 和 `tcwv` | `"pressure"` | `True` | `0.05` |
| 缺少 `sp` 或 `tcwv` | `"pressure"` | `False` | `None` |
| 任意数据集，`vertical_level="h"` | `"simpson"` | `False` | `None` |

对 ERA5（37 层）和 GFS，`sp` 和 `tcwv` 使 ZTD 变化约 1 mm。ECMWF 公开数据（HRES 和 ENS，13 或 14 层）需要这两个变量才能达到最好的精度，缺少时日志中会给出警告。

所有选项都可以自行指定：

```python
# 例：ECMWF 公开数据，地面变量在单独的文件中
zg = ZTDNWMGenerator(nwm_path="ens_pl.nc", location=loc, surface_path="ens_sfc.nc")

# 例：恢复加入自动选项之前的结果
zg = ZTDNWMGenerator(
    nwm_path="era5_pl.nc",
    location=loc,
    integration_method="simpson",
    resample_p=None,
    refractive_index_constants="rueger2002",
)
```

### run()

执行 ZTD 计算流程。

**返回** `DataFrame`，包含以下列：

| 列名 | 类型 | 说明 |
|------|------|------|
| `time` | datetime64 | 时间戳 |
| `site` | str | 站点标识符 |
| `ztd` | float | 天顶对流层延迟（mm） |

当 `interp_to_site=False` 时，额外包含 `h` 列（高度层，单位 m）。`resample_p="auto"` 插入的层不会输出。

处理集合产品（如包含多个成员的 EDA）时，输出会包含 `number` 列标识各集合成员。

若最终结果中存在 NaN 值，抛出 `ValueError`。

---

## 计算方法

### 高程系统转换

NWM 提供位势，需转换为椭球高。转换路径为：

$$
\Phi \text{ (位势)} \to H_{gp} \text{ (位势高度)} \to H \text{ (正高)} \to h \text{ (椭球高)}
$$

| 符号 | 名称 | 单位 | 说明 |
|------|------|------|------|
| $\Phi$ | 位势 | m^2/s^2 | NWM 原始变量 `z` |
| $H_{gp}$ | 位势高度 | m | IFS 定义 $H_{gp} = \Phi / g_0$ |
| $H$ | 正高 | m | 相对于大地水准面 |
| $h$ | 椭球高 | m | 相对于 WGS84 椭球面 |

**第一步**：位势转位势高度（ECMWF, 2021）：

$$
H_{gp} = \frac{\Phi}{g_0}
$$

**第二步**：位势高度转正高（Mahoney, 2001）：

$$
H = \frac{R(\varphi) \cdot H_{gp}}{\dfrac{g(\varphi)}{g_0} \cdot R(\varphi) - H_{gp}}
$$

其中：

$$
g(\varphi) = g_e \cdot \frac{1 + k \sin^2\varphi}{\sqrt{1 - e^2 \sin^2\varphi}}, \quad R(\varphi) = \frac{a}{1 + f + m - 2f \sin^2\varphi}
$$

| 常数 | 值 | 描述 | 来源 |
|------|------|------|------|
| $g_0$ | 9.80665 m/s^2 | WMO 标准重力 | ECMWF (2021) |
| $g_e$ | 9.7803253359 m/s^2 | WGS84 赤道重力 | Mahoney (2001) |
| $k$ | 1.931853 x 10^-3 | Somigliana 常数 | Mahoney (2001) |
| $e$ | 0.081819 | WGS84 第一偏心率 | Mahoney (2001) |
| $a$ | 6378137.0 m | WGS84 长半轴 | Mahoney (2001) |
| $f$ | 0.003352811 | WGS84 地球扁率 | Mahoney (2001) |
| $m$ | 0.003449787 | WGS84 重力比 | Mahoney (2001) |

**第三步**：正高转椭球高：

$$
h = H + N
$$

其中 $N$ 为大地水准面差距，使用 EGM96 模型计算，以保持与 ECMWF IFS 模式定义一致。

### 水汽压计算

水汽压 $e$ 由比湿 $q$ 和气压 $p$ 计算：

$$
e = \frac{q \cdot p}{\epsilon + (1 - \epsilon) \cdot q}
$$

其中 $\epsilon = R_d / R_v \approx 0.622$（干空气与水汽气体常数比）。

### 大气折射率

总折射率为静力学和非静力学（湿）分量之和：

$$
N = N_h + N_w
$$

静力学分量与湿空气密度 $\rho_m$ 成正比。折射率公式由 `refractive_index_constants` 参数选择。

**`"aparicio2026"`**（默认）：由干空气密度 $\rho_d$ 和水汽密度 $\rho_w$（kg/m^3）计算折射率（Aparicio, 2026）：

$$
N = N_0 \left(1 + \frac{10^{-6}}{6} N_0\right), \quad N_0 = A_d \thinspace \rho_d + A_w \thinspace \rho_w
$$

$$
A_d = 222.662 + 0.097 \tau, \quad A_w = 6703.5 + 6393.5 \tau, \quad \tau = \frac{273.15}{T} - 1
$$

其中 $N_h \propto A_d (\rho_d + \rho_w)$， $N_w \propto (A_w - A_d) \rho_w$。干空气系数由 N2、O2、Ar 和 CO2 的实验室极化率（Schmidt and Moldover, 2003）和 2026 年的大气成分得到。该系数随大气成分略有变化：采用 2000 年的大气成分时，ZTD 相差不到 0.1 mm。

**`"rueger2002"` 或自定义常数** $(k_1, k_2, k_3)$：

$$
N_h = k_1 R_d \rho_m, \quad N_w = k_2' \frac{e}{T} + k_3 \frac{e}{T^2}, \quad k_2' = k_2 - k_1 \frac{R_d}{R_v}
$$

| 常数 | `"rueger2002"` | 单位 | 来源 |
|------|----------------|------|------|
| $k_1$ | 77.689 | K/hPa | Rueger (2002) |
| $k_2$ | 71.2952 | K/hPa | Rueger (2002) |
| $k_3$ | 375463 | K^2/hPa | Rueger (2002) |
| $R_d$ | 287.0597 | J/(kg K) | ECMWF (2021) |
| $R_v$ | 461.5250 | J/(kg K) | ECMWF (2021) |

```python
# 例：使用 Bevis et al. (1994) 的常数 (k1, k2, k3)
custom = (77.60, 70.40, 373900.0)
zg = ZTDNWMGenerator(nwm_path="data.nc", location=loc, refractive_index_constants=custom)
```

用 Rueger (2002) 的常数计算，ZTD 约比默认公式大 3 mm，因为其单位密度的干空气折射率高 0.16%。原因有两点：

- 约 0.06%： $k_1$ 在真实空气中测得，而这里由理想气体状态方程计算密度。同温同压下，真实空气的密度比理想气体大约 0.06%。
- 约 0.10%：两者采用的实验数据不同。

### 数值积分与边界条件

ZTD 由模型层内的数值积分和模型顶层以上的边界条件两部分组成：

$$
\text{ZTD}(h) = 10^{-6} \int_h^{h_{top}} N \thinspace dh + \text{ZTD}_{top}
$$

积分节点可配置：

- `vertical_level = "pressure_level"`：直接使用模型定义的原始气压层作为积分节点。
- `vertical_level = "h"`：先将气象参数重采样到固定间隔的椭球高网格（间隔由 `resample_h` 指定），然后在该网格上执行积分。该模式需执行气象参数垂直插值和外推步骤。

积分方法由 `integration_method` 指定：

- `integration_method = "simpson"`：用 Simpson 法对高度积分。 $N$ 随高度呈指数而非抛物线变化，层间隔越大，误差越大。
- `integration_method = "pressure"`：利用静力平衡方程 $dp = -\rho_m g \thinspace dh$，改为对气压积分：

$$
\text{ZTD} = 10^{-6} \int_{p_{top}}^{p} \frac{N_h + N_w}{\rho_m \thinspace g(\varphi, H)} \thinspace dp + \text{ZTD}_{top}
$$

采用 `"pressure"` 时，每层内两个分量分别积分：

- 静力学分量： $N_h / \rho_m$ 近似为常数，延迟只取决于空气质量和重力，与气压层之间的温度无关。重力随高度近似线性变化，因此层内被积函数按 $\ln p$ 线性变化积分。
- 湿分量：假定被积函数 $y = 10^{-6} N_w \thinspace p / (\rho_m g)$ 随 $\ln p$ 呈指数变化，该层的延迟为

$$
\Delta \text{ZWD} = \frac{y_{i+1} - y_i}{\ln y_{i+1} - \ln y_i} \cdot \ln \frac{p_{i+1}}{p_i}
$$

正高 $H$ 处的重力为 $g(\varphi, H) = g(\varphi) \cdot \left(\dfrac{R(\varphi)}{R(\varphi) + H}\right)^2$，与前述高程转换一致。

该方法要求廓线完整。地面以下的层被掩膜的数据，请使用 `vertical_level="h"`。

顶层 ZTD 仅考虑静力学延迟 ZHD，采用 Davis 改进的 Saastamoinen 模型：

$$
\text{ZTD}_{top} = \text{ZHD} = \frac{0.0022768 \cdot p}{1 - 0.00266 \cos(2\varphi) - 0.00028 \cdot h \times 10^{-3}}
$$

其中 $p$ 为气压（hPa）， $\varphi$ 为纬度（rad）， $h$ 为椭球高（m）。

### 整层水汽总量约束

气压层较少的产品不包含相邻两层之间的湿度变化。整层水汽总量 `tcwv` 由 NWM 在全部模式层上积分得到，包含这部分信息。设置 `constrain_tcwv=True` 时，调整原始气压层之间的比湿，使其与 `tcwv` 一致。

**已知量**：原始气压层上的比湿 $q_i$，以及 `tcwv` 的定义，其中 $p_s$ 为地面气压（`sp`）：

$$
\frac{1}{g_0} \int_0^{p_s} q \thinspace dp = \text{tcwv}
$$

**步骤 1**：在原始气压层之间插入层，使 $x = \ln p$ 的间隔不超过 `resample_p`。 $\ln q$ 和 $T$ 随 $x$ 线性插值，得到初值 $q_b$ 和温度 $T$。

**步骤 2**：上述条件不能唯一确定廓线。按照约束变分分析的原则（Zhang and Lin, 1997），取满足条件的最小调整量。令 $\delta(x) = \ln(q / q_b)$：

$$
\min_\delta \int \left(\frac{d\delta}{dx}\right)^2 dx \quad \text{s.t.} \quad \delta(x_i) = 0, \quad \frac{1}{g_0} \int_0^{p_s} q_b \thinspace e^{\delta} \thinspace dp = \text{tcwv}
$$

引入拉格朗日乘子 $\lambda$，对 $\delta$ 取一阶近似，欧拉-拉格朗日方程为：

$$
\frac{d^2 \delta}{dx^2} = -\lambda \frac{q_b \thinspace p}{g_0} \quad (p \le p_s), \qquad \frac{d^2 \delta}{dx^2} = 0 \quad (p > p_s)
$$

其解为 $\delta = \lambda \phi(x)$， $\phi$ 由 $q_b \thinspace p / g_0$ 在每层内积分两次得到，具有以下性质：

- 原始气压层上的比湿不变。
- 当层内 $q_b \thinspace p$ 为常数时， $\phi \propto s(1 - s)$，其中 $s$ 为层内相对位置。层越厚、水汽越多，调整量越大。
- 地面以下的层不调整。
- $q$ 始终为正。

**步骤 3**：用牛顿法由整层水汽总量条件求解 $\lambda$。比湿不超过液态水面饱和值（Buck, 1981；ECMWF, 2021）：

$$
e_{sat} = 6.1121 \exp\left(17.502 \thinspace \frac{T - 273.16}{T - 32.19}\right)
$$

**步骤 4**：由静力平衡方程计算插入层的高度，并按原始层厚缩放。

该约束恢复的是整层水汽总量，不是准确的垂直分布；ZTD 对垂直分布较不敏感。气压层较密时对 ZTD 影响很小。`sp` 和 `tcwv` 须与气压层数据来自同一产品、时间和网格。无法与 `tcwv` 一致时，日志中会给出警告。

### 气象参数垂直插值和外推

设置 `vertical_level = "h"` 时执行此步骤。将原始气压层上的气象参数 $(T, p, e)$ 重采样到等间距椭球高网格 $h_k$。

**插值**（ $h_k \ge h_{bottom}$）：

- 气压 $p$ 和水汽压 $e$ 随高度呈指数变化，采用对数线性插值
- 温度 $T$ 随高度近似线性变化，采用线性插值

**外推**（ $h_k < h_{bottom}$，低于模型底层）：

- 水汽压保持定值：

$$
e = e_{bottom}
$$

- 温度采用标准递减率 6.5 K/km（WMO, 2024）：

$$
T = T_{bottom} + 0.0065 \cdot (h_{bottom} - h_k)
$$

- 气压采用虚温气压计公式（WMO, 2024）：

$$
p = p_{bottom} \cdot \exp\left(\frac{g_0 \cdot (h_{bottom} - h_k)}{R_d \cdot T_{mv}}\right)
$$

其中虚温：

$$
T_{mv} = 0.5(T_{bottom} + T) + 0.12 \cdot e_{bottom}
$$

### 对流层延迟垂直插值与外推

数值积分生成所有站点坐标和高度层上的三维 ZTD 数据。设置 `interp_to_site=True` 时将 ZTD 插值或外推至站点高程。

**插值**（站点在相邻高度层之间， $h_{site} \ge h_{bottom}$）：

采用对数线性插值。设 $h_i$ 和 $h_{i+1}$ 为包围站点的相邻高度层：

$$
\ln \text{ZTD}(h_{site}) = \ln \text{ZTD}_i + \frac{h_{site} - h_i}{h_{i+1} - h_i} \cdot \left( \ln \text{ZTD}_{i+1} - \ln \text{ZTD}_i \right)
$$

采用 `integration_method="pressure"` 时，改用三次 Hermite 插值，斜率由折射率给出： $d\text{ZTD}/dh = -10^{-6} N$。

**外推**（站点低于最低高度层， $h_{site} < h_{bottom}$）：

1. 按上节方法外推底层气象参数到站点高度，计算站点折射率 $N_{site}$。
2. 梯形积分外推层的延迟增量：

$$
\Delta \text{ZTD} = 10^{-6} \cdot \frac{N_{bottom} + N_{site}}{2} \cdot (h_{bottom} - h_{site})
$$

$$
\text{ZTD}_{site} = \text{ZTD}_{bottom} + \Delta \text{ZTD}
$$

---

## 参考文献

- Aparicio, J. M. (2026). An update to the expression of atmospheric refractivity for GNSS signals. *Atmospheric Measurement Techniques*, 19, 5135-5155. https://doi.org/10.5194/amt-19-5135-2026
- ECMWF (2021). *IFS documentation CY47R3 -- Part IV: Physical processes*. Chapter 12.
- Mahoney, M. J. (2001). A discussion of various measures of altitude. *NASA Jet Propulsion Laboratory*.
- Rueger, J. M. (2002). Refractive index formulae for radio waves. *Proceedings of the FIG XXII International Congress*.
- Schmidt, J. W., & Moldover, M. R. (2003). Dielectric permittivity of eight gases measured with cross capacitors. *International Journal of Thermophysics*, 24, 375-403.
- Buck, A. L. (1981). New equations for computing vapor pressure and enhancement factor. *Journal of Applied Meteorology*, 20, 1527-1532.
- Zhang, M. H., & Lin, J. L. (1997). Constrained variational analysis of sounding data based on column-integrated budgets of mass, heat, moisture, and momentum: Approach and application to ARM measurements. *Journal of the Atmospheric Sciences*, 54(11), 1503-1524.
- Davis, J. L., et al. (1985). Geodesy by radio interferometry: Effects of atmospheric modeling errors on estimates of baseline length. *Radio Science*, 20(6).
- World Meteorological Organization. (2024). *Guide to Instruments and Methods of Observation: Volume I -- Measurement of Meteorological Variables* (WMO-No. 8, 2024 ed.). Geneva, Switzerland: WMO.
