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

单层数据用于[比湿修正](#比湿修正)，HRES 和 ENS 的气压层较少，建议提供。单层数据在单独的文件中时，通过 `nwm_single_level_path` 传入。

---

## ZTDNWMGenerator

### 构造函数

```python
ZTDNWMGenerator(
    nwm_pressure_level_path,
    location=None,
    *,
    nwm_single_level_path=None,
    output_mode="point",
    horizontal_interpolation_method="linear",
    egm_type="egm96-5",
    tcwv_humidity_correction=True,
    resample_p=0.05,
    refractive_index_constants="aparicio2026",
    integration_level="pressure",
    resample_h=(None, None, 50),
    n_jobs=-1,
    time_batch_size=None,
    progress_mode="rich",
)
```

### 参数

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `nwm_pressure_level_path` | str / Path | 必需 | NWM pressure level 数据文件路径 |
| `nwm_single_level_path` | str / Path | `None` | NWM single level 数据文件路径，用于比湿修正。`nwm_pressure_level_path` 的文件已包含这些变量时不需要 |
| `location` | DataFrame | `None` | 需要计算 ZTD 的位置，包含 `site`（名称）、`lat`（纬度，°）、`lon`（经度，°）和 `alt`（椭球高，m）四列。为 `None` 时计算 NWM 各网格点的 ZTD 垂直剖面 |
| `output_mode` | str | `"point"` | 输出形式：`"point"` 输出给定高程处的 ZTD，`"vertical_profile"` 输出 ZTD 垂直剖面（详见 [run()](#run)） |
| `horizontal_interpolation_method` | str | `"linear"` | 水平插值方法，传递给 `scipy.interpolate.RegularGridInterpolator` |
| `egm_type` | str | `"egm96-5"` | 大地水准面模型：`"egm96-5"` 或 `"egm2008-1"` |
| `tcwv_humidity_correction` | bool | `True` | 是否用 `tcwv` 修正气压层之间的比湿（详见[比湿修正](#比湿修正)）。缺少单层数据时不修正 |
| `resample_p` | float | `0.05` | 修正比湿时，在气压层之间插入新层的最大 $\ln p$ 间隔，0.05 约合高度 400 m（详见[比湿修正](#比湿修正)） |
| `refractive_index_constants` | str / tuple | `"aparicio2026"` | 折射率公式：`"aparicio2026"`、`"rueger2002"` 或自定义常数 `(k1, k2, k3)`（详见[大气折射率](#大气折射率)） |
| `integration_level` | str | `"pressure"` | 数值积分所用的垂直层：`"pressure"` 为气压层，`"height"` 为等间距高度层（详见[数值积分与边界条件](#数值积分与边界条件)） |
| `resample_h` | tuple | `(None, None, 50)` | 设置 `integration_level="height"` 时使用的高度网格，依次为最低高度、最高高度和间隔（m）。最低或最高高度为 `None` 时由数据自动确定（详见[气象参数垂直插值和外推](#气象参数垂直插值和外推)） |
| `n_jobs` | int | `-1` | 并行线程数，`-1` 使用全部 CPU |
| `time_batch_size` | int / None | `None` | 设置后按此大小分批处理时间维度，降低内存峰值 |
| `progress_mode` | str | `"rich"` | 进度显示模式：`"rich"`（动态显示）或 `"simple"`（日志输出） |

### run()

执行 ZTD 计算流程，返回 `DataFrame`，内容由参数 `output_mode` 决定。若结果中存在 NaN 值，抛出 `ValueError`。

#### 给定位置的 ZTD

设置 `output_mode="point"`（默认）时，返回给定经纬度和高程处的 ZTD：

| 列名 | 类型 | 说明 |
|------|------|------|
| `time` | datetime64 | 时间戳 |
| `site` | str | 位置名称 |
| `ztd` | float | 天顶对流层延迟（mm） |

#### ZTD 垂直剖面

设置 `output_mode="vertical_profile"` 时，返回给定经纬度处各高度层的 ZTD：

| 列名 | 类型 | 说明 |
|------|------|------|
| `time` | datetime64 | 时间戳 |
| `site` | str | 位置名称 |
| `h` | float | 高度层的椭球高（m） |
| `ztd` | float | 该高度层的天顶对流层延迟（mm） |

#### 集合产品

数据包含多个集合成员（如 ENS、EDA）时，额外附带 `number` 列，表示集合成员的编号。

---

## 计算方法

计算步骤和对应的参数如下，表中为参数的默认设置：

| 步骤 | 计算内容 | 参数 |
|------|------|------|
| 1 | 水平插值：将气压层数据插值到站点经纬度 | `horizontal_interpolation_method="linear"` |
| 2 | [高程系统转换](#高程系统转换)：将位势转换为椭球高 | `egm_type="egm96-5"` |
| 3 | [水汽压计算](#水汽压计算) | - |
| 4 | [比湿修正](#比湿修正)：用整层水汽总量修正气压层之间的比湿 | `tcwv_humidity_correction=True` |
| 5 | [气象参数垂直插值和外推](#气象参数垂直插值和外推)：重采样到等间距椭球高 | `resample_h=(None, None, 50)`，仅用于 `integration_level="height"` |
| 6 | [大气折射率](#大气折射率) | `refractive_index_constants="aparicio2026"` |
| 7 | [数值积分与边界条件](#数值积分与边界条件)：由折射率计算各层 ZTD | `integration_level="pressure"` |
| 8 | [对流层延迟垂直插值与外推](#对流层延迟垂直插值与外推)：将 ZTD 插值到给定高程 | `output_mode="point"` |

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

其中 $N$ 为大地水准面差距，由参数 `egm_type` 指定的模型计算。默认 `egm_type="egm96-5"`（EGM96），与 ECMWF IFS 模式定义一致。

### 水汽压计算

水汽压 $e$ 由比湿 $q$ 和气压 $p$ 计算：

$$
e = \frac{q \cdot p}{\epsilon + (1 - \epsilon) \cdot q}
$$

其中 $\epsilon = R_d / R_v \approx 0.622$（干空气与水汽气体常数比）。

### 比湿修正

由模式层数据计算 ZTD 精度最高，但模式层数据量大，公开产品大多只提供由模式层插值得到的气压层数据：ERA5 为 37 层，GFS 为 33 层，HRES 和 ENS 仅 14 层。层数较少时，气压层数据不能准确反映比湿的垂直变化，湿延迟的误差随之增大。

`tcwv` 由模式对全部模式层的比湿积分得到，不受气压层数影响。湿延迟与水汽总量近似成正比（Bevis et al., 1994），因此以 `tcwv` 为约束，修正气压层之间的比湿。

设置 `tcwv_humidity_correction=True`（默认）且提供 `sp` 和 `tcwv` 时执行此步骤。

**第一步**：在气压层之间插入新层，用于表示两层之间的比湿。新层的 $\ln p$ 间隔不超过 `resample_p`（默认 0.05，约 400 m），其 $T$ 和 $\ln q$ 随 $\ln p$ 线性插值，得到比湿初值 $q_b$。

**第二步**：调整新层的比湿，使水汽总量等于 `tcwv`。原始气压层的比湿由模式给出，保持不变。调整后的比湿为：

$$
q = q_b \exp(\lambda \phi)
$$

指数形式保证比湿为正。 $\phi$ 决定调整量在各高度的分配，系数 $\lambda$ 决定调整的大小。

$\lambda$ 由水汽总量的定义求出，其中 $p_s$ 为地面气压 `sp`：

$$
\frac{1}{g_0} \int_0^{p_s} q \thinspace dp = \text{tcwv}
$$

仅由水汽总量不能唯一确定 $\phi$。这里采用约束变分法（Zhang and Lin, 1997），在满足水汽总量的各种调整中，取随高度变化最平缓的一种，以免引入数据中没有的垂直结构。由此得到 $\phi$ 的方程（一阶近似），其边界条件为 $\phi$ 在原始气压层上等于 0：

$$
\frac{d^2 \phi}{dx^2} = -\frac{q_b \thinspace p}{g_0}, \quad x = \ln p
$$

调整后的比湿不超过饱和比湿。饱和比湿由饱和水汽压 $e_{sat}$（hPa）计算（Buck, 1981）：

$$
e_{sat} = 6.1121 \exp\left(17.502 \thinspace \frac{T - 273.16}{T - 32.19}\right)
$$

地面以下的层不计入水汽总量，不作调整。

**第三步**：计算新层的高度。新层没有位势数据，其高度由静力平衡方程计算，原始气压层的高度不变。

下图为 14 个气压层的实例（ERA5，波兰 Józefosław，2026-07-03 00 UTC）。修正前水汽总量偏小 1.6 kg/m^2，ZTD 偏小 10.2 mm；修正后 ZTD 误差为 0.2 mm。

![比湿修正](images/humidity_correction.png)

下表以 ERA5 模式层数据计算的 ZTD 为参考，给出欧洲约 3000 站 2026 年 7 月 7 个时次的均方根误差。参考值由 137 个模式层的温度、比湿和位势逐层积分得到，各层气压由地面气压和静力平衡方程计算。14 层取自 ERA5 的 37 个气压层，与 HRES 和 ENS 的气压层相同。

| 气压层数 | 修正前 | 修正后 |
|------|------|------|
| 14 | 5.6 mm | 1.1 mm |
| 37 | 1.3 mm | 1.0 mm |

### 气象参数垂直插值和外推

设置 `integration_level="height"` 时执行此步骤。将原始气压层上的气象参数 $(T, p, e)$ 重采样到等间距椭球高网格 $h_k$，网格的最低、最高高度和间隔由 `resample_h=(h_min, h_max, interval)` 设置。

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

### 大气折射率

大气折射率 $N$ 由干空气和水汽共同引起。计算 ZTD 时，将其分为静力学分量和非静力学（湿）分量（Davis et al., 1985）：

$$
N = N_h + N_w
$$

静力学分量 $N_h$ 与湿空气密度 $\rho_m$ 成正比。大气满足静力平衡，密度沿高度的积分由气压决定，因此静力学延迟可以由气压准确计算。湿分量 $N_w$ 为水汽引起的其余部分，取决于水汽压和温度。

干空气、水汽和湿空气的密度由理想气体状态方程计算：

$$
\rho_d = \frac{p - e}{R_d T}, \quad \rho_w = \frac{e}{R_v T}, \quad \rho_m = \rho_d + \rho_w
$$

其中 $R_d = 287.0597$ J/(kg K) 和 $R_v = 461.5250$ J/(kg K) 分别为干空气和水汽的气体常数（ECMWF, 2021）。

$N_h$ 和 $N_w$ 有以下计算公式，通过参数 `refractive_index_constants` 选择：

| 设置 | 公式 |
|------|------|
| `refractive_index_constants="aparicio2026"`（默认） | [Aparicio (2026)](#aparicio-2026) |
| `refractive_index_constants="rueger2002"` | [Rueger (2002)](#rueger-2002) |
| `refractive_index_constants=(k1, k2, k3)` | [自定义常数](#自定义常数) |

前两种公式依据的实验室测量数据不同，Rueger (2002) 的 ZTD 约大 1.5 mm。

#### Aparicio (2026)

设置 `refractive_index_constants="aparicio2026"`（默认）时使用。

气体的折射率由分子在电磁场中的极化引起，与密度近似成正比。因此，该公式直接由干空气和水汽的密度计算折射率：

$$
N = c \thinspace (A_d \rho_d + A_w \rho_w)
$$

其中 $A_d$ 和 $A_w$ 为干空气和水汽单位密度的折射率（m^3/kg），由实验室测量确定，随温度变化：

$$
A_d = 222.662 + 0.097 \tau, \quad A_w = 6703.5 + 6393.5 \tau, \quad \tau = \frac{273.15}{T} - 1
$$

$c$ 为密度较大时偏离正比关系的修正，在地面附近约为 1.00005：

$$
c = 1 + \frac{10^{-6}}{6} (A_d \rho_d + A_w \rho_w)
$$

将 $\rho_d = \rho_m - \rho_w$ 代入，得到静力学分量和湿分量：

$$
N_h = c A_d \rho_m, \quad N_w = c (A_w - A_d) \rho_w
$$

#### Rueger (2002)

设置 `refractive_index_constants="rueger2002"` 时使用。

该公式由气压、水汽压和温度计算折射率：

$$
N = k_1 \frac{p - e}{T} + k_2 \frac{e}{T} + k_3 \frac{e}{T^2}
$$

三项依次为干空气的贡献、水汽分子诱导偶极矩的贡献和水汽分子永久偶极矩的贡献。常数由实验测定：

| 常数 | 值 | 单位 | 来源 |
|------|------|------|------|
| $k_1$ | 77.689 | K/hPa | Rueger (2002) |
| $k_2$ | 71.2952 | K/hPa | Rueger (2002) |
| $k_3$ | 375463 | K^2/hPa | Rueger (2002) |

**第一步**：修正 $k_1$。 $k_1$ 由真实空气测得，而本程序的密度按理想气体计算。在测定 $k_1$ 的标准状态（1013.25 hPa，273.15 K）下，真实空气的密度比理想气体大 0.0588%。直接使用 $k_1$ 会使单位密度的折射率偏大相同的比例，ZTD 约偏大 1.3 mm。因此将 $k_1$ 乘以干空气的压缩因子 $Z_d$，即理想气体密度与真实密度之比（Healy, 2009）：

$$
\tilde{k}_1 = k_1 Z_d
$$

$Z_d$ 由 Owens (1967) 的公式计算（Kleijer, 2004，式 4.31），其中 $p$ 的单位为 hPa：

$$
Z_d^{-1} = 1 + p \left(57.90 \times 10^{-8} - \frac{9.4581 \times 10^{-4}}{T} + \frac{0.25844}{T^2}\right)
$$

代入标准状态，得 $Z_d = 1 / 1.000588$。干空气单位密度的折射率几乎不随气压和温度变化，因此各高度使用同一个 $\tilde{k}_1$。

**第二步**：将折射率分为静力学分量和湿分量。将 $(p - e) / T = R_d (\rho_m - \rho_w)$ 代入干空气项，与 $\rho_m$ 成正比的部分为 $N_h$，其余为 $N_w$：

$$
N_h = \tilde{k}_1 R_d \rho_m
$$

$$
N_w = k_2' \frac{e}{T} + k_3 \frac{e}{T^2}, \quad k_2' = k_2 - \tilde{k}_1 \frac{R_d}{R_v}
$$

#### 自定义常数

设置 `refractive_index_constants=(k1, k2, k3)` 时使用。公式与 Rueger (2002) 相同，但不修正 $k_1$，即 $Z_d = 1$：

```python
# 例：使用 Bevis et al. (1994) 的常数 (k1, k2, k3)
custom = (77.60, 70.40, 373900.0)
zg = ZTDNWMGenerator(nwm_pressure_level_path="data.nc", location=loc, refractive_index_constants=custom)
```

### 数值积分与边界条件

ZTD 由模型层内的数值积分和模型顶层以上的边界条件两部分组成：

$$
\text{ZTD}(h) = 10^{-6} \int_h^{h_{top}} N \thinspace dh + \text{ZTD}_{top}
$$

数值积分在哪种垂直层上进行，由参数 `integration_level` 设置：

| 设置 | 积分方法 |
|------|------|
| `integration_level="pressure"`（默认） | [对气压积分](#对气压积分) |
| `integration_level="height"` | [对高度积分](#对高度积分) |

部分产品（如 MERRA-2）将低于地面的气压层设为缺测值（NaN）。此时程序给出警告，并按[气象参数垂直插值和外推](#气象参数垂直插值和外推)中的外推方法，由最低的有效气压层补齐这些层。

#### 对气压积分

设置 `integration_level="pressure"`（默认）时使用。静力平衡方程 $dh = -dp / (\rho_m g)$ 将对高度的积分转换为对气压的积分：

$$
\text{ZTD} = 10^{-6} \int_{p_{top}}^{p} \frac{N_h + N_w}{\rho_m \thinspace g} \thinspace dp + \text{ZTD}_{top}
$$

该积分以气压层为节点逐层计算。由于 $N_h$ 与 $\rho_m$ 成正比，静力学分量的被积函数 $f$ 随高度变化很小，层间距较大时仍能准确积分。设 $f$ 在层内随 $\ln p$ 线性变化，则第 $i$ 层与第 $i+1$ 层之间的静力学延迟为：

$$
\Delta \text{ZHD} = f_{i+1} \thinspace p_{i+1} - f_i \thinspace p_i - \frac{f_{i+1} - f_i}{\ln (p_{i+1} / p_i)} (p_{i+1} - p_i), \quad f = \frac{10^{-6} N_h}{\rho_m \thinspace g}
$$

水汽随高度近似按指数递减，因此设湿分量 $y$ 在层内随 $\ln p$ 按指数变化，湿延迟为：

$$
\Delta \text{ZWD} = \frac{y_{i+1} - y_i}{\ln (y_{i+1} / y_i)} \ln \frac{p_{i+1}}{p_i}, \quad y = \frac{10^{-6} N_w \thinspace p}{\rho_m \thinspace g}
$$

式中正高 $H$ 处的重力为：

$$
g = g(\varphi) \cdot \left(\frac{R(\varphi)}{R(\varphi) + H}\right)^2
$$

#### 对高度积分

设置 `integration_level="height"` 时使用。先将气象参数[重采样到等间距椭球高网格](#气象参数垂直插值和外推)，再用 Simpson 法对高度积分。

#### 顶层以上的延迟

顶层 ZTD 仅考虑静力学延迟 ZHD，采用 Davis 改进的 Saastamoinen 模型：

$$
\text{ZTD}_{top} = \text{ZHD} = \frac{0.0022768 \cdot p}{1 - 0.00266 \cos(2\varphi) - 0.00028 \cdot h \times 10^{-3}}
$$

其中 $p$ 为气压（hPa）， $\varphi$ 为纬度（rad）， $h$ 为椭球高（m）。

### 对流层延迟垂直插值与外推

数值积分得到给定经纬度处各高度层的 ZTD，即 ZTD 垂直剖面。`output_mode="point"`（默认）时，再将 ZTD 插值或外推到给定高程。

**插值**（站点在相邻高度层之间， $h_{site} \ge h_{bottom}$）：

设 $h_i$ 和 $h_{i+1}$ 为包围站点的相邻高度层， $w = (h_{site} - h_i) / (h_{i+1} - h_i)$。

采用三次 Hermite 插值，两端的导数为 $-10^{-6} N$：

$$
\text{ZTD}(h_{site}) = (1 + 2w)(1 - w)^2 \text{ZTD}_i + w^2 (3 - 2w) \text{ZTD}_{i+1} - 10^{-6} (h_{i+1} - h_i) \left[ w (1 - w)^2 N_i - w^2 (1 - w) N_{i+1} \right]
$$

**外推**（站点低于最低高度层， $h_{site} < h_{bottom}$）：

1. 按[气象参数外推](#气象参数垂直插值和外推)的方法将底层气象参数外推到站点高度，计算站点折射率 $N_{site}$。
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
- World Meteorological Organization. (2024). *Guide to Instruments and Methods of Observation: Volume I -- Measurement of Meteorological Variables* (WMO-No. 8, 2024 ed.). Geneva, Switzerland: WMO.
- Zhang, M. H., & Lin, J. L. (1997). Constrained variational analysis of sounding data based on column-integrated budgets of mass, heat, moisture, and momentum: Approach and application to ARM measurements. *Journal of the Atmospheric Sciences*, 54(11), 1503-1524.
