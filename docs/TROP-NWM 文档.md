# TROP-NWM 文档

## 概述

TROP-NWM 从三维数值天气模式（NWM）数据计算天顶对流层延迟（ZTD）。输入气象数据可从 [ECMWF Climate Data Store](https://cds.climate.copernicus.eu/) 获取。输入文件须包含：

- **温度**（`t`，K）
- **位势**（`z`，m^2/s^2）
- **比湿**（`q`，kg/kg）

数据需位于气压层上，包含纬度、经度和时间维度。

以下两个地面变量可选，用于修正气压层之间的比湿，提高精度（详见[气压层之间的比湿修正](#气压层之间的比湿修正)）：

- **地面气压**（`sp`，Pa）
- **整层水汽总量**（`tcwv`，kg/m^2；GFS 中为 `pwat`）

它们属于单层数据。ECMWF 公开数据和 GFS 的完整文件中已经包含；ERA5 需从“ERA5 hourly data on single levels”数据集另外下载，用 `surface_path` 传入。

支持 NetCDF 和 GRIB 文件，读取 GRIB 需要安装 `cfgrib`。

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
| `resample_p` | float / str / None | `"auto"` | 在气压层之间插入新层时， $\ln p$ 的最大间隔。`None`：不插入 |
| `integration_method` | str | `"auto"` | `"simpson"`：对高度积分；`"pressure"`：对气压积分（详见[数值积分与边界条件](#数值积分与边界条件)） |
| `surface_path` | str / Path | `None` | 含 `sp` 和 `tcwv` 的文件路径。`nwm_path` 已包含这两个变量时不需要 |
| `constrain_tcwv` | bool / str | `"auto"` | 是否用 `tcwv` 修正气压层之间的比湿（见[气压层之间的比湿修正](#气压层之间的比湿修正)） |

### 自动选项

`integration_method`、`constrain_tcwv` 和 `resample_p` 默认为 `"auto"`，根据数据自动确定，实际采用的选项会写入日志：

- 有 `sp` 和 `tcwv`：对气压积分，并修正气压层之间的比湿。
- 缺少其中任何一个：只对气压积分。

ECMWF 公开数据（HRES 和 ENS）只有 13 或 14 层，建议提供 `sp` 和 `tcwv`。ERA5（37 层）和 GFS 的层较密，这两个变量只使 ZTD 变化约 1 mm。

`vertical_level="h"` 时始终使用 Simpson 法，这三个参数不起作用。

```python
# 例：地面变量在单独的文件中
zg = ZTDNWMGenerator(nwm_path="ens_pl.nc", location=loc, surface_path="ens_sfc.nc")

# 例：与 0.1.0 版的结果一致
zg = ZTDNWMGenerator(
    nwm_path="era5_pl.nc",
    location=loc,
    integration_method="simpson",
    resample_p=None,
    refractive_index_constants=(77.689, 71.2952, 375463.0),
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

### 气压层之间的比湿修正

气压层数据只给出各层上的比湿。相邻两层可相距 1 km 以上，其间的湿层或干层没有记录，只能由上下两层插值。对 14 层的数据，夏季由此产生的 ZTD 误差约 6 mm。

整层水汽总量 `tcwv` 由 NWM 用全部模式层积分得到，包含层间的水汽。因此数据中有 `sp` 和 `tcwv` 时，用它修正层间的比湿，误差可降到约 1 mm。没有这两个变量时跳过此步骤。

**第一步**：在原始气压层之间插入新层，得到比湿的初值 $q_b$。

- 新层按 $\ln p$ 等间隔插入，间隔不超过 `resample_p`。 $\ln p$ 近似与高度成线性关系，默认值 0.05 相当于约 400 m；继续减小间隔，ZTD 的变化不到 0.1 mm。
- 温度 $T$ 随 $\ln p$ 线性插值；比湿随高度近似指数递减，因此对 $\ln q$ 线性插值。

**第二步**：修正新层的比湿，使整层积分等于 `tcwv`：

$$
q = q_b \exp(\lambda \phi), \quad \frac{1}{g_0} \int_0^{p_s} q \thinspace dp = \text{tcwv}
$$

指数形式保证 $q$ 始终为正。 $\phi$ 决定修正量在垂直方向上的分配， $\lambda$ 决定修正量的大小。满足 `tcwv` 的分配方式有无穷多种，这里采用约束变分法（Zhang and Lin, 1997），取随 $x = \ln p$ 变化最平缓的一种，以免引入数据中没有的结构。取一阶近似，其解满足：

$$
\frac{d^2 \phi}{dx^2} = -\frac{q_b \thinspace p}{g_0}, \quad \phi = 0 \text{（原始气压层）}
$$

- 原始气压层上的比湿是模式输出，保持不变，所以 $\phi$ 在这些层上为 0。
- 层越厚、水汽越多， $\phi$ 越大。插值误差也主要出现在这些位置。
- `tcwv` 只包含地面以上的水汽，所以地面以下的层不修正。

每条廓线只有一个未知数 $\lambda$，由上面的积分条件迭代求解。修正后的比湿不超过饱和比湿，饱和水汽压为（Buck, 1981；ECMWF, 2021）：

$$
e_{sat} = 6.1121 \exp\left(17.502 \thinspace \frac{T - 273.16}{T - 32.19}\right)
$$

**第三步**：由静力平衡方程计算新层的高度，并按原始层厚缩放，使原始气压层的高度不变。

`sp` 和 `tcwv` 须与气压层数据来自同一产品、时间和网格。

### 大气折射率

总折射率为静力学和非静力学（湿）分量之和：

$$
N = N_h + N_w
$$

折射率公式由 `refractive_index_constants` 参数选择。

**`"aparicio2026"`**（默认，Aparicio, 2026）：由干空气密度 $\rho_d$ 和水汽密度 $\rho_w$ 计算，系数来自实验室测量。

$$
\rho_d = \frac{p - e}{R_d T}, \quad \rho_w = \frac{e}{R_v T}, \quad \rho_m = \rho_d + \rho_w
$$

$$
N_h = c A_d \rho_m, \quad N_w = c (A_w - A_d) \rho_w, \quad c = 1 + \frac{10^{-6}}{6} (A_d \rho_d + A_w \rho_w)
$$

$$
A_d = 222.662 + 0.097 \tau, \quad A_w = 6703.5 + 6393.5 \tau, \quad \tau = \frac{273.15}{T} - 1
$$

其中 $\rho_m$ 为湿空气密度，密度单位为 kg/m^3， $e$ 和 $p$ 的单位为 Pa。

**`"rueger2002"`**（Rueger, 2002）：由气压和温度计算。

$$
N_h = k_1 Z_d R_d \rho_m, \quad N_w = k_2' \frac{e}{T} + k_3 \frac{e}{T^2}, \quad k_2' = k_2 - k_1 Z_d \frac{R_d}{R_v}
$$

其中 $Z_d$ 为干空气的压缩因子，即同温同压下理想气体密度与真实空气密度之比（Owens, 1967；Kleijer, 2004）：

$$
Z_d^{-1} = 1 + p_d \left(57.90 \times 10^{-8} - \frac{9.4581 \times 10^{-4}}{T} + \frac{0.25844}{T^2}\right)
$$

式中 $p_d$ 的单位为 hPa， $T$ 的单位为 K。

$k_1$ 对应真实空气的密度，而积分使用理想气体密度，因此将 $k_1$ 乘以 $Z_d$，使两者一致。 $Z_d$ 按 $k_1$ 对应的标准状态（273.15 K、1013.25 hPa）计算，即 $Z_d = 1 / 1.000588$（Healy, 2009）。不作此修正，ZTD 会偏大约 1.3 mm。

| 常数 | 值 | 单位 | 来源 |
|------|------|------|------|
| $k_1$ | 77.689 | K/hPa | Rueger (2002) |
| $k_2$ | 71.2952 | K/hPa | Rueger (2002) |
| $k_3$ | 375463 | K^2/hPa | Rueger (2002) |
| $R_d$ | 287.0597 | J/(kg K) | ECMWF (2021) |
| $R_v$ | 461.5250 | J/(kg K) | ECMWF (2021) |

修正后，Rueger (2002) 的 ZTD 仍比默认公式约大 1.5 mm，因为两者依据的实验数据不同。

**自定义常数 `(k1, k2, k3)`**：使用与 `"rueger2002"` 相同的公式，但不作压缩性修正，即 $Z_d = 1$。

```python
# 例：使用 Bevis et al. (1994) 的常数 (k1, k2, k3)
custom = (77.60, 70.40, 373900.0)
zg = ZTDNWMGenerator(nwm_path="data.nc", location=loc, refractive_index_constants=custom)
```

### 数值积分与边界条件

ZTD 由模型层内的数值积分和模型顶层以上的边界条件两部分组成：

$$
\text{ZTD}(h) = 10^{-6} \int_h^{h_{top}} N \thinspace dh + \text{ZTD}_{top}
$$

积分节点可配置：

- `vertical_level = "pressure_level"`：使用气压层作为积分节点，包括上述步骤插入的层。
- `vertical_level = "h"`：先将气象参数重采样到固定间隔的椭球高网格（间隔由 `resample_h` 指定），然后在该网格上执行积分。该模式需执行气象参数垂直插值和外推步骤。

积分方法由 `integration_method` 指定：

**`"simpson"`**：用 Simpson 法对高度积分。该方法假定 $N$ 在节点之间按抛物线变化，而 $N$ 实际随高度近似指数递减。节点间隔大时误差明显，14 层数据可达 1 cm 以上。

**`"pressure"`**（气压层上的默认方法）：由静力平衡方程 $dh = -dp / (\rho_m g)$，将对高度的积分改为对气压的积分：

$$
\text{ZTD} = 10^{-6} \int_{p_{top}}^{p} \frac{N_h + N_w}{\rho_m \thinspace g} \thinspace dp + \text{ZTD}_{top}
$$

两个分量在层内的变化规律不同，因此分别积分：

- 静力学分量： $N_h$ 与 $\rho_m$ 成正比，相除后几乎为常数，只剩重力 $g$ 随高度的缓慢变化。层内按 $\ln p$ 线性变化积分，即使层很厚也足够准确。
- 湿分量：水汽随高度近似指数递减，因此假定 $y = 10^{-6} N_w \thinspace p / (\rho_m g)$ 在层内随 $\ln p$ 按指数变化，积分为

$$
\Delta \text{ZWD} = \frac{y_{i+1} - y_i}{\ln y_{i+1} - \ln y_i} \cdot \ln \frac{p_{i+1}}{p_i}
$$

正高 $H$ 处的重力由高程转换中的 $g(\varphi)$ 和 $R(\varphi)$ 得到：

$$
g = g(\varphi) \cdot \left(\frac{R(\varphi)}{R(\varphi) + H}\right)^2
$$

如果数据中地面以下的层是缺测值，则不能使用 `"pressure"`，请设置 `vertical_level="h"`。

顶层 ZTD 仅考虑静力学延迟 ZHD，采用 Davis 改进的 Saastamoinen 模型：

$$
\text{ZTD}_{top} = \text{ZHD} = \frac{0.0022768 \cdot p}{1 - 0.00266 \cos(2\varphi) - 0.00028 \cdot h \times 10^{-3}}
$$

其中 $p$ 为气压（hPa）， $\varphi$ 为纬度（rad）， $h$ 为椭球高（m）。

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

设 $h_i$ 和 $h_{i+1}$ 为包围站点的相邻高度层， $w = (h_{site} - h_i) / (h_{i+1} - h_i)$。

- 采用 `"simpson"` 时，使用对数线性插值：

$$
\ln \text{ZTD}(h_{site}) = \ln \text{ZTD}_i + w \cdot \left( \ln \text{ZTD}_{i+1} - \ln \text{ZTD}_i \right)
$$

- 采用 `"pressure"` 时，使用三次 Hermite 插值。ZTD 随高度的变化率就是 $-10^{-6} N$，在两端的高度层上已知，同时使用两端的 ZTD 和变化率，层间隔大时更准确：

$$
\text{ZTD}(h_{site}) = (1 + 2w)(1 - w)^2 \text{ZTD}_i + w^2 (3 - 2w) \text{ZTD}_{i+1} - 10^{-6} (h_{i+1} - h_i) \left[ w (1 - w)^2 N_i - w^2 (1 - w) N_{i+1} \right]
$$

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
- Buck, A. L. (1981). New equations for computing vapor pressure and enhancement factor. *Journal of Applied Meteorology*, 20, 1527-1532.
- Zhang, M. H., & Lin, J. L. (1997). Constrained variational analysis of sounding data based on column-integrated budgets of mass, heat, moisture, and momentum: Approach and application to ARM measurements. *Journal of the Atmospheric Sciences*, 54(11), 1503-1524.
- Davis, J. L., et al. (1985). Geodesy by radio interferometry: Effects of atmospheric modeling errors on estimates of baseline length. *Radio Science*, 20(6).
- Owens, J. C. (1967). Optical refractive index of air: Dependence on pressure, temperature and composition. *Applied Optics*, 6(1), 51-59.
- Kleijer, F. (2004). *Troposphere modeling and filtering for precise GPS leveling*. Publications on Geodesy 56, Netherlands Geodetic Commission. https://doi.org/10.54419/qz77xn
- Healy, S. (2009). *Refractivity coefficients used in the assimilation of GPS radio occultation measurements*. GRAS SAF Report 09.
- World Meteorological Organization. (2024). *Guide to Instruments and Methods of Observation: Volume I -- Measurement of Meteorological Variables* (WMO-No. 8, 2024 ed.). Geneva, Switzerland: WMO.
