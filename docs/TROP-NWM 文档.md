# TROP-NWM 文档

## 概述

TROP-NWM 从三维数值天气模式（NWM）数据计算天顶对流层延迟（ZTD）。

### 输入数据

| 数据 | 变量 | 单位 | ERA5 | HRES / ENS | GFS |
|------|------|------|------|------|------|
| **气压层数据**（必需） | 温度 | K | `t` | `t` | `t` |
| | 比湿 | kg/kg | `q` | `q` | `q` |
| | 位势 / 位势高度 | m^2/s^2 / m | `z` | `gh` | `gh` |
| **单层数据**（可选） | 地面气压 | Pa | `sp` | `sp` | `sp` |
| | 整层水汽总量 | kg/m^2 | `tcwv` | `tcwv` | `pwat` |
| **气压层数** | | | 37 | 14 | 33 |
| **下载** | | | [气压层](https://cds.climate.copernicus.eu/datasets/reanalysis-era5-pressure-levels)、[单层](https://cds.climate.copernicus.eu/datasets/reanalysis-era5-single-levels) | [ECMWF 公开数据](https://www.ecmwf.int/en/forecasts/datasets/open-data) | [NOMADS](https://nomads.ncep.noaa.gov/cgi-bin/filter_gfs_0p25.pl) |

表中的变量名可自动识别，不需要改名。单层数据用于[修正气压层之间的比湿](#气压层之间的比湿修正)，气压层越少作用越大，因此使用 HRES 和 ENS 时建议提供。

单层数据与气压层数据不在同一文件时（例如 ERA5），用 `surface_path` 传入。

---

## ZTDNWMGenerator

### 构造函数

```python
ZTDNWMGenerator(
    nwm_path,
    location=None,
    surface_path=None,
    vertical_coordinate="pressure",
    resample_h=(None, None, 50),
    correct_humidity=True,
    horizontal_interpolation_method="linear",
    refractive_index_constants="aparicio2026",
    egm_type="egm96-5",
    interp_to_site=True,
    time_batch_size=None,
    progress_mode="rich",
)
```

除 `nwm_path` 和 `location` 外，其余参数须按名称传入。

### 参数

**输入数据**

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `nwm_path` | str / Path | 必需 | NWM 气象数据文件路径 |
| `location` | DataFrame | `None` | 站点坐标，包含 `lat`、`lon`、`alt`、`site` 列。为 `None` 时输出 NWM 原始网格上的垂直剖面 |
| `surface_path` | str / Path | `None` | 含 `sp` 和 `tcwv` 的文件路径。`nwm_path` 已包含这两个变量时不需要 |

**计算方法**

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `vertical_coordinate` | str | `"pressure"` | `"pressure"`：在气压层上对气压积分。`"height"`：先重采样到等间距椭球高，再对高度积分（见[数值积分与边界条件](#数值积分与边界条件)） |
| `resample_h` | tuple | `(None, None, 50)` | 仅用于 `"height"`：椭球高网格 `(最低, 最高, 间隔)`，单位米。`None` 自动确定 |
| `correct_humidity` | bool | `True` | 用 `sp` 和 `tcwv` 修正气压层之间的比湿（见[气压层之间的比湿修正](#气压层之间的比湿修正)）。数据中没有这两个变量时不修正 |
| `horizontal_interpolation_method` | str | `"linear"` | 水平插值方法，传递给 `scipy.interpolate.RegularGridInterpolator` |
| `refractive_index_constants` | str / tuple | `"aparicio2026"` | 折射率公式：`"aparicio2026"`、`"rueger2002"` 或自定义常数 `(k1, k2, k3)`（见[大气折射率](#大气折射率)） |
| `egm_type` | str | `"egm96-5"` | 大地水准面模型：`"egm96-5"` 或 `"egm2008-1"` |

**输出与运行**

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `interp_to_site` | bool | `True` | `True`：输出站点 ZTD；`False`：输出完整垂直剖面 |
| `time_batch_size` | int / None | `None` | 设置后按此大小分批处理时间维度，降低内存峰值 |
| `progress_mode` | str | `"rich"` | 进度显示模式：`"rich"`（进度条）或 `"simple"`（日志输出） |

```python
# 例：地面变量在单独的文件中
zg = ZTDNWMGenerator("ens_pl.nc", location, surface_path="ens_sfc.nc")

# 例：在间隔 50 m 的椭球高上计算
zg = ZTDNWMGenerator("era5_pl.nc", location, vertical_coordinate="height", resample_h=(None, None, 50))
```

### run()

执行 ZTD 计算流程。

**返回** `DataFrame`，包含以下列：

| 列名 | 类型 | 说明 |
|------|------|------|
| `time` | datetime64 | 时间戳 |
| `site` | str | 站点标识符 |
| `ztd` | float | 天顶对流层延迟（mm） |

当 `interp_to_site=False` 时，额外包含 `h` 列（高度层，单位 m）。修正比湿时插入的层不会输出。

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

**问题**：气压层数据只给出各层上的比湿，相邻两层可相距 1 km 以上。两层之间的湿层或干层没有记录，只能由上下两层插值，积分得到的水汽总量因此有误差。

下图是一个实例（ERA5，波兰 Józefosław，2026 年 7 月 3 日 00 UTC，只使用 ECMWF 公开数据的 14 个气压层）。700 至 850 hPa 之间的实际比湿（黑线）高于插值结果（橙线），水汽总量少算 1.6 kg/m^2，ZTD 偏小 10.2 mm。

![气压层之间的比湿](images/humidity_correction.png)

**思路**：NWM 另外给出整层水汽总量 `tcwv`，由全部模式层积分得到，包含两层之间的水汽。湿延迟与水汽总量近似成正比，1 kg/m^2 约对应 6.4 mm（Bevis et al., 1994）。因此，只要调整两层之间的比湿，使水汽总量等于 `tcwv`，ZTD 就基本准确。

修正后（蓝线）水汽总量与 `tcwv` 一致，ZTD 误差降至 0.2 mm。`tcwv` 只约束总量，不能恢复比湿的实际垂直分布，所以蓝线与黑线并不重合。

对欧洲约 3000 个测站，以 ERA5 全部 137 个模式层的积分结果为参考，2026 年 7 月 ZTD 的均方根误差为：

| 输入的气压层 | 不修正 | 修正 |
|------|------|------|
| 14 层（ECMWF 公开数据） | 5.6 mm | 1.1 mm |
| 37 层（ERA5） | 1.3 mm | 1.0 mm |

**计算步骤**：

**第一步**：在原始气压层之间插入新层，得到比湿的初值 $q_b$。温度 $T$ 随 $\ln p$ 线性插值；比湿随高度近似指数递减，因此对 $\ln q$ 线性插值。新层的 $\ln p$ 间隔不超过 0.05，约合高度 400 m；进一步减小间隔，ZTD 变化的标准差不到 0.1 mm。

**第二步**：调整新层的比湿，使水汽总量等于 `tcwv`：

$$
q = q_b \exp(\lambda \phi), \quad \frac{1}{g_0} \int_0^{p_s} q \thinspace dp = \text{tcwv}
$$

其中 $p_s$ 为地面气压 `sp`。指数形式使 $q$ 始终为正。 $\phi$ 决定调整量在垂直方向上如何分配， $\lambda$ 决定调整量的大小。

满足 `tcwv` 的分配方式有无穷多种。这里参照约束变分分析（Zhang and Lin, 1997）的原则：在满足整层约束的前提下，对原廓线的改动最小。具体取调整量随 $x = \ln p$ 变化最平缓的一种，即使 $\int (\lambda \thinspace d\phi / dx)^2 dx$ 最小。由变分法，在一阶近似下得到：

$$
\frac{d^2 \phi}{dx^2} = -\frac{q_b \thinspace p}{g_0}, \quad \phi = 0 \text{（原始气压层）}
$$

- 原始气压层上的比湿是模式输出，应保持不变，所以 $\phi = 0$。
- 层越厚、水汽越多， $\phi$ 越大。插值误差也主要出现在这些层。
- `tcwv` 只包含地面以上的水汽，所以地面以下的层不调整。

每条廓线只有一个未知数 $\lambda$，由积分条件迭代求解。调整后的比湿不超过饱和值，饱和水汽压为（Buck, 1981；ECMWF, 2021）：

$$
e_{sat} = 6.1121 \exp\left(17.502 \thinspace \frac{T - 273.16}{T - 32.19}\right)
$$

式中 $e_{sat}$ 的单位为 hPa， $T$ 的单位为 K。

**第三步**：由静力平衡方程计算新层的高度，并按原始层厚缩放，使原始气压层的高度不变。

`sp` 和 `tcwv` 须与气压层数据来自同一产品、时间和网格。

### 大气折射率

折射率 $N = 10^6 (n - 1)$（ $n$ 为折射指数）分为静力学分量 $N_h$ 和非静力学（湿）分量 $N_w$（Davis et al., 1985）：

$$
N = N_h + N_w
$$

$N_h$ 与湿空气密度 $\rho_m$ 成正比，其积分只取决于气压；与水汽有关的其余部分归入 $N_w$。密度由理想气体状态方程计算，与 NWM 计算位势高度时的假定一致：

$$
\rho_d = \frac{p - e}{R_d T}, \quad \rho_w = \frac{e}{R_v T}, \quad \rho_m = \rho_d + \rho_w
$$

其中 $\rho_d$、 $\rho_w$ 为干空气和水汽的密度， $R_d = 287.0597$、 $R_v = 461.5250$ J/(kg K) 为气体常数（ECMWF, 2021）。

折射率公式由 `refractive_index_constants` 选择：

| 选项 | 公式的依据 | ZTD 相对默认值 |
|------|------|------|
| `"aparicio2026"`（默认） | 气体分子的实验室测量值，直接由密度计算 | - |
| `"rueger2002"` | 多组折射率实测值的平均，由气压和温度计算 | 约大 1.5 mm |
| `(k1, k2, k3)` | 用户指定，公式与 `"rueger2002"` 相同 | 取决于常数 |

#### `"aparicio2026"`

$$
N_h = c A_d \rho_m, \quad N_w = c (A_w - A_d) \rho_w
$$

$$
A_d = 222.662 + 0.097 \tau, \quad A_w = 6703.5 + 6393.5 \tau, \quad \tau = \frac{273.15}{T} - 1
$$

$$
c = 1 + \frac{10^{-6}}{6} (A_d \rho_d + A_w \rho_w)
$$

$A_d$ 和 $A_w$ 是干空气和水汽单位密度的折射率（m^3/kg）。水分子有永久偶极矩，其折射率随温度变化明显，所以 $A_w$ 的温度项很大。 $c$ 为密度的二阶修正，地面附近约为 1.00006。公式和系数均来自 Aparicio (2026)。

#### `"rueger2002"`

Rueger (2002) 给出：

$$
N = k_1 \frac{p_d}{T} + k_2 \frac{e}{T} + k_3 \frac{e}{T^2}
$$

其中 $p_d = p - e$， $k_1 = 77.689$ K/hPa， $k_2 = 71.2952$ K/hPa， $k_3 = 375463$ K^2/hPa，气压单位为 hPa。

**压缩性修正**：积分需要的是单位密度的折射率。 $k_1$ 由真实空气的折射率得到，而同温同压下，真实空气的密度略大于理想气体。上面的 $\rho_d$ 按理想气体计算，因此要乘以干空气的压缩因子 $Z_d$（理想气体密度与真实空气密度之比），两者才一致：

$$
k_1' = k_1 Z_d, \quad Z_d^{-1} = 1 + p_d \left(57.90 \times 10^{-8} - \frac{9.4581 \times 10^{-4}}{T} + \frac{0.25844}{T^2}\right)
$$

$Z_d$ 的公式来自 Owens (1967)，见 Kleijer (2004) 式 4.31。与 Healy (2009) 相同， $Z_d$ 取标准状态（273.15 K、1013.25 hPa）的值 1 / 1.000588。干空气单位密度的折射率几乎不随气压和温度变化，因此只需修正这一个常数。修正后 ZTD 减小约 1.3 mm。

**分为两个分量**（Davis et al., 1985）：

$$
N_h = k_1' R_d \rho_m, \quad N_w = k_2' \frac{e}{T} + k_3 \frac{e}{T^2}, \quad k_2' = k_2 - k_1' \frac{R_d}{R_v}
$$

其中 $R_d \rho_m$ 的单位为 hPa/K。

#### 自定义常数 `(k1, k2, k3)`

公式与 `"rueger2002"` 相同，但不作压缩性修正（ $k_1' = k_1$），因为有些文献的常数已经考虑了压缩性，例如 Thayer (1974)。

```python
# 例：使用 Bevis et al. (1994) 的常数 (k1, k2, k3)
custom = (77.60, 70.40, 373900.0)
zg = ZTDNWMGenerator("data.nc", location, refractive_index_constants=custom)
```

### 数值积分与边界条件

ZTD 由模型层内的数值积分和模型顶层以上的边界条件两部分组成：

$$
\text{ZTD}(h) = 10^{-6} \int_h^{h_{top}} N \thinspace dh + \text{ZTD}_{top}
$$

垂直坐标由 `vertical_coordinate` 选择。

**`"pressure"`**（默认）：以气压层为积分节点，包括修正比湿时插入的层。由静力平衡方程 $dh = -dp / (\rho_m g)$，将对高度的积分改为对气压的积分：

$$
\text{ZTD} = 10^{-6} \int_{p_{top}}^{p} \frac{N_h + N_w}{\rho_m \thinspace g} \thinspace dp + \text{ZTD}_{top}
$$

相邻气压层可相距 1 km 以上，层内的变化规律决定积分精度。两个分量的变化规律不同，因此分别积分：

- 静力学分量： $N_h$ 与 $\rho_m$ 成正比，相除后几乎为常数，只剩重力 $g$ 随高度的缓慢变化。层内按 $\ln p$ 线性变化积分，层很厚时也足够准确。
- 湿分量：水汽随高度近似指数递减，因此假定 $y = 10^{-6} N_w \thinspace p / (\rho_m g)$ 在层内随 $\ln p$ 按指数变化，积分为

$$
\Delta \text{ZWD} = \frac{y_{i+1} - y_i}{\ln y_{i+1} - \ln y_i} \cdot \ln \frac{p_{i+1}}{p_i}
$$

正高 $H$ 处的重力由高程转换中的 $g(\varphi)$ 和 $R(\varphi)$ 得到：

$$
g = g(\varphi) \cdot \left(\frac{R(\varphi)}{R(\varphi) + H}\right)^2
$$

**`"height"`**：先将气象参数重采样到 `resample_h` 指定的等间距椭球高网格（见[气象参数垂直插值和外推](#气象参数垂直插值和外推)），再用 Simpson 法对高度积分。用于以下情况：

- 地面以下的气压层为缺测值，此时不能使用 `"pressure"`。
- 需要各站在相同椭球高上的 ZTD 剖面。

其余情况建议使用 `"pressure"`，它不需要重采样。两种坐标的 ZTD 平均相差不到 1 mm。

顶层 ZTD 仅考虑静力学延迟 ZHD，采用 Davis 改进的 Saastamoinen 模型：

$$
\text{ZTD}_{top} = \text{ZHD} = \frac{0.0022768 \cdot p}{1 - 0.00266 \cos(2\varphi) - 0.00028 \cdot h \times 10^{-3}}
$$

其中 $p$ 为气压（hPa）， $\varphi$ 为纬度（rad）， $h$ 为椭球高（m）。

### 气象参数垂直插值和外推

设置 `vertical_coordinate="height"` 时执行此步骤。将原始气压层上的气象参数 $(T, p, e)$ 重采样到等间距椭球高网格 $h_k$。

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

采用三次 Hermite 插值。ZTD 随高度的变化率就是 $-10^{-6} N$，在两端的高度层上已知；同时使用两端的 ZTD 和变化率，层间隔大时也足够准确：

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
- Bevis, M., et al. (1994). GPS meteorology: Mapping zenith wet delays onto precipitable water. *Journal of Applied Meteorology*, 33(3), 379-386.
- Buck, A. L. (1981). New equations for computing vapor pressure and enhancement factor. *Journal of Applied Meteorology*, 20, 1527-1532.
- Davis, J. L., et al. (1985). Geodesy by radio interferometry: Effects of atmospheric modeling errors on estimates of baseline length. *Radio Science*, 20(6), 1593-1607. https://doi.org/10.1029/RS020i006p01593
- ECMWF (2021). *IFS documentation CY47R3 -- Part IV: Physical processes*. Chapter 12.
- Healy, S. (2009). *Refractivity coefficients used in the assimilation of GPS radio occultation measurements*. GRAS SAF Report 09. https://rom-saf.eumetsat.int/general-documents/gsr/gsr_09.pdf
- Kleijer, F. (2004). *Troposphere modeling and filtering for precise GPS leveling*. Publications on Geodesy 56, Netherlands Geodetic Commission. https://doi.org/10.54419/qz77xn
- Mahoney, M. J. (2001). A discussion of various measures of altitude. *NASA Jet Propulsion Laboratory*.
- Owens, J. C. (1967). Optical refractive index of air: Dependence on pressure, temperature and composition. *Applied Optics*, 6(1), 51-59.
- Rueger, J. M. (2002). Refractive index formulae for radio waves. *Proceedings of the FIG XXII International Congress*. https://www.fig.net/resources/proceedings/fig_proceedings/fig_2002/Js28/JS28_rueger.pdf
- Thayer, G. D. (1974). An improved equation for the radio refractive index of air. *Radio Science*, 9(10), 803-807.
- World Meteorological Organization. (2024). *Guide to Instruments and Methods of Observation: Volume I -- Measurement of Meteorological Variables* (WMO-No. 8, 2024 ed.). Geneva, Switzerland: WMO.
- Zhang, M. H., & Lin, J. L. (1997). Constrained variational analysis of sounding data based on column-integrated budgets of mass, heat, moisture, and momentum: Approach and application to ARM measurements. *Journal of the Atmospheric Sciences*, 54(11), 1503-1524.
