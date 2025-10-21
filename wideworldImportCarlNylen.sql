--Kontrollerar om databasen finns, annars skapas den.
IF NOT EXISTS (SELECT * FROM sys.databases WHERE name = 'WWI_DW')
BEGIN
    CREATE DATABASE WWI_DW; 
END
GO

-- Sätter storleken på databasen till 300 MB
ALTER DATABASE WWI_DW
MODIFY FILE (
NAME = WWI_DW,
SIZE = 300MB
);

--sätter autogrowth till 100 MB som automatiskt ökar filstorleken när det behövs.
ALTER DATABASE WWI_DW
	MODIFY FILE (
	NAME = WWI_DW, FILEGROWTH = 100MB 
	);

-- Använd databasen
USE WWI_DW;
GO

-- Skapa en tabell för ordrar (Customers). Jag har valt nvarchar om bolaget skulle köpa upp utländska företag. Jag har valt att gå efter rådatan.
IF NOT EXISTS (SELECT * FROM INFORMATION_SCHEMA.TABLES WHERE TABLE_NAME = 'DimCustomer')
BEGIN
    CREATE TABLE DimCustomer (
        CustomerKey INT IDENTITY(1,1) PRIMARY KEY, -- surrogatnyckel
		CustomerId INT not null,
        CustomerName NVARCHAR(100) not null,
        CustomerCategoryName NVARCHAR(50) not null
    );
END
GO

-- Skapa en tabell för personal (SalesPerson)
IF NOT EXISTS (SELECT * FROM INFORMATION_SCHEMA.TABLES WHERE TABLE_NAME = 'DimSalesPerson')
BEGIN
    CREATE TABLE DimSalesPerson (
        SalespersonPersonKey INT IDENTITY(1,1) PRIMARY KEY, -- surrogatnyckel döp om till salespersonpersonkey
		SalespersonPersonID INT ,
        LastName NVARCHAR(50) not null,
        FullName NVARCHAR(50) not null
    );
END
GO

-- Skapa en tabell för kunder (Produkter)
IF NOT EXISTS (SELECT * FROM INFORMATION_SCHEMA.TABLES WHERE TABLE_NAME = 'DimProduct')
BEGIN
    CREATE TABLE DimProduct (
        ProductKey INT IDENTITY(1,1) PRIMARY KEY, -- surrogatnyckel
        SKUNumber INT not null,
        ProductName NVARCHAR(100) not null
    );
END
GO

-- Skapa en tabell för datum efter kravställningen (DimDate)
IF NOT EXISTS (SELECT * FROM INFORMATION_SCHEMA.TABLES WHERE TABLE_NAME = 'DimDate')
BEGIN
	CREATE TABLE DimDate (
		OrderDateKey INT PRIMARY KEY,   -- Datum i formatet ÅÅÅÅMMDD (surrogatnyckel)
		Date DATE,                      -- Datum i formatet ÅÅÅÅ-MM-DD
		Year INT,                       -- År
		Month tinyint,                  -- Månad som siffra
		Weekday tinyint,				-- Veckodag som siffra (1 = Måndag, 7 = Söndag)
		MonthName VARCHAR(20),          -- Månadens namn på svenska
		WeekdayName VARCHAR(20),		-- Veckodagens namn på svenska
		Week tinyint,                   -- Veckonummer
		Day tinyint,                    -- Dag i månaden
		Quarter tinyint,                -- Kvartal som siffra
		QuarterName VARCHAR(2),         -- Kvartalets namn (Q1-Q4)
		Vardag tinyint					-- Returnerar 1 om det är måndag till fredag
	);
END;


/* Skapar en faktatabell för sales (FactSales). Skapar även foreign keys mellan faktatabell och dimensionstabeller.
Denna faktatabell skapas efter dimensionstabellerna för att constraintsen ska kunna fungera*/
IF NOT EXISTS (SELECT * FROM INFORMATION_SCHEMA.TABLES WHERE TABLE_NAME = 'FactSales') -- kollar så tabellen inte existerar
BEGIN
    CREATE TABLE FactSales (
		SalesID INT IDENTITY(1,1) PRIMARY KEY,  --Unik primärnyckel som börjar på 1 och ökar med 1, primärnycklar har alltid "not null" som constraints
        OrderDatekey INT not null,
		CustomerKey INT not null,
		SalespersonPersonKey INT not null,
        Productkey INT not null,
		Quantity INT,
		UnitPrice DECIMAL(10,2),
        Sales DECIMAL(10,2), -- för att undvika en calculated column har jag gjort beräkningen i insert istället
    );
END
GO

--Varje Constraint skapar en koppling till en dimensionstabell. Alla har satser för att scriptet kan köras igen
IF NOT EXISTS (
	SELECT * FROM sys.foreign_keys WHERE name = 'FK_FactSales_Customer' 
	) 
	BEGIN
		ALTER TABLE FactSales 
		ADD CONSTRAINT FK_FactSales_Customer FOREIGN KEY (CustomerKey) 
		REFERENCES dbo.DimCustomer(CustomerKey) 
		END;

IF NOT EXISTS (
	SELECT * FROM sys.foreign_keys WHERE name = 'FK_FactSales_Date'		--FK_FactSales_Date är ett tillgivet namn till kopplingen precis som Customer osv.
	) 
	BEGIN 
		ALTER TABLE FactSales
		ADD CONSTRAINT FK_FactSales_Date FOREIGN KEY (OrderDateKey)
		REFERENCES dbo.DimDate(OrderDateKey)							--REFERENCES pekar på tabellnamn och kolumn i dimensionstabellen.
		END;

IF NOT EXISTS (
	SELECT * FROM sys.foreign_keys WHERE name = 'FK_FactSales_Product'
	) 
	BEGIN
		ALTER TABLE FactSales 
		ADD CONSTRAINT FK_FactSales_Product FOREIGN KEY (ProductKey)	--Det som står inom parentes är kolumnen från fakta-tabellen.
		REFERENCES dbo.dimProduct(ProductKey) 
		END;

IF NOT EXISTS (
	SELECT * FROM sys.foreign_keys WHERE name = 'FK_FactSales_Salesperson'
	) 
	BEGIN
		ALTER TABLE FactSales 
		ADD CONSTRAINT FK_FactSales_Salesperson FOREIGN KEY (SalespersonPersonKey)
		REFERENCES dbo.DimSalesperson(SalespersonPersonKey) 
		END;

/*här har jag skapat non clustered Index på tre olika dimensioner alla med Dimensionernas ID.
alla satser har en sats så de inte kan skapas igen.
Emellanåt kan jag tycka att dessa index saktar ner själva skapandet av inserten. det händer inte alltid
men ibland. Eftersom primärnycklar redan innehåller index gick det snabbare med dem.
Detta ska jag medge var ganska svårt att första.*/

	IF NOT EXISTS (SELECT name FROM sys.indexes WHERE name = 'IX_DimCustomer_CustomerID')
BEGIN
    CREATE NONCLUSTERED INDEX IX_DimCustomer_CustomerID ON DimCustomer(CustomerID)
END

IF NOT EXISTS (SELECT name FROM sys.indexes WHERE name = 'IX_DimSalesPerson_SalespersonPersonID')
BEGIN
    CREATE NONCLUSTERED INDEX IX_DimSalesPerson_SalespersonPersonID ON DimSalesPerson(SalespersonPersonID)
END

IF NOT EXISTS (SELECT name FROM sys.indexes WHERE name = 'IX_DimProduct_SkuNumber')
BEGIN
    CREATE NONCLUSTERED INDEX IX_DimProduct_SkuNumber ON DimProduct(SkuNumber)
END

-- Använd databasen
Use WWI_DW 
--Sätter in data i dimcustomer genom en join på WideWorldImporters.Sales.Customers och CustomerCategories
INSERT INTO WWI_DW.dbo.dimcustomer (
		CustomerID, CustomerName, CustomerCategoryName
		)
SELECT
    c.CustomerID,
    c.CustomerName,
    cc.CustomerCategoryName
FROM WideWorldImporters.Sales.Customers c
JOIN WideWorldImporters.Sales.CustomerCategories cc 
    ON c.CustomerCategoryID = cc.CustomerCategoryID
	WHERE NOT EXISTS ( -- Med denna sats kan det inte bli dubletter. Jag har lagt en liknande sådan på varje Insert kolumn
    SELECT 1 FROM WWI_DW.dbo.DimCustomer d 
    WHERE d.CustomerID = c.CustomerID);

Go

--sätter in relevant data i Dimsalesperson från Wideworldimporters.Application.People
INSERT INTO WWI_DW.dbo.dimsalesPerson (
			SalespersonPersonID, Lastname, Fullname
			) 
SELECT 
    a.PersonID,
    RIGHT(a.Fullname, CHARINDEX(' ', REVERSE(a.Fullname)) - 1) AS Lastname,  -- Funktionen hämtar efternamnet (Last name) från en fullständigt namnsträng.
    a.Fullname
FROM WideWorldImporters.Application.People a
WHERE a.IsSalesperson = 1  -- Filtrerar så att endast säljare inkluderas.
  AND NOT EXISTS ( -- inga dubletter
      SELECT 1 
      FROM WWI_DW.dbo.DimSalesPerson d
      WHERE d.SalespersonPersonID = a.PersonID
  );
GO
--sätter in data i Dimproduct från WideWorldImporters.warehouse.stockitems
Insert INTO WWI_DW.dbo.Dimproduct (
			SkuNumber, ProductName
			)
Select
	w.StockItemID, 
	w.StockItemName
FROM WideWorldImporters.warehouse.stockitems w 
	WHERE NOT EXISTS ( --inga dubletter
    SELECT 1 
    FROM WWI_DW.dbo.Dimproduct dp
    WHERE dp.SkuNumber = w.StockItemID
);

/*snodde denna från Mikael eftersom jag fick problem med den jag gjorde själv.
Den slutade aldrig tänka när man körde scriptet igen. Förmodligen blev det något konstigt med loopen. Här har jag gjort en procedur utav Dimdate*/
create proc usp_FillDimDate @StartDate date, @EndDate date 
as 
Begin
	-- utgå från Currentdate 
	declare @CurrentDate date 
	set @CurrentDate = @StartDate

	-- växla till svenska
	set language svenska

	-- stäng av räknaren
	set nocount on 

	-- select 
	while @CurrentDate <= @EndDate		-- loop från startdatum till slutdatum
	begin
		insert into DimDate --Fyller DimDate med datum och eftersom det är svenska datumnamn så behövs lite extra Formatering. Jag gjorde den lite avskalad i text.
		 (  
        OrderDateKey, Date, Year, Month, MonthName, Weekday, WeekdayName,  
        Week, Day, Quarter, QuarterName, Vardag
    )  
			select 
    
        CONVERT(INT, FORMAT(@CurrentDate, 'yyyyMMdd')) AS DateID,  
        @CurrentDate AS Date,											-- Datum i formatet ÅÅÅÅ-MM-DD
        YEAR(@CurrentDate) AS Year,										-- År
        MONTH(@CurrentDate) AS Month,									-- Månad som siffra
        FORMAT(@CurrentDate, 'MMMM', 'sv-SE') AS MonthName,				--FORMAT 'sv-SE' (culture) används för att få månadens namn på svenska.
		DATEPART(WEEKDAY, @StartDate) AS Weekday,						-- Veckodag som siffra (1 = Måndag, 7 = Söndag)
        FORMAT(@CurrentDate, 'dddd', 'sv-SE') AS WeekdayName,			--FORMAT 'sv-SE' (culture) används för att få veckodagens namn på svenska.
		DATEPART(ISO_WEEK, @CurrentDate) AS Week,						-- Veckonummer
        DAY(@CurrentDate) AS Day,										-- Dag i månaden
        DATEPART(QUARTER, @CurrentDate) AS Quarter,						-- Kvartal som siffra
        CONCAT('Q', DATEPART(QUARTER, @CurrentDate)) AS QuarterName,		--kvartalsnamn (Q1-Q4)
		case 
					when DATEPART(weekday, @CurrentDate) <= 5 then 1   -- mån-fre = returnera 1
					else 0	-- lör-sön = returnera 0
					end as 'Vardag'
				where cast(format(@CurrentDate, 'yyyyMMdd') as int) not in		-- kontroll att datumet inte finns sedan tidigare
					(
					select OrderDateKey from DimDate
					)
		
	
		-- växla @CurrentDate till nästa dag
		set @CurrentDate = dateadd(day, 1, @CurrentDate)
	end


	-- växla tillbaka till engelska
	set language english

	-- slå på räknaren igen
	set nocount off 

end
go
--Fyller i mängden datum i dimdate
exec usp_FillDimDate '2013-01-01', '2023-12-31'


/*Fylla in i FactSales. Eftersom jag vill visa vad vi har sålt för (fakturaposter) så har jag valt att ta data från InvoiceLines istället för OrderLines.
Procedurmässigt hade det varit i princip samma sak i scriptet men i min mening så visar man här den riktiga försäljningen eller total sales.
Det är oftast det företag vill veta för att ta strategiska beslut samt att det står i uppgiften 
"Ditt företag kommer köra igång ett system för Business Intelligence". */
INSERT INTO WWI_DW.dbo.FactSales ( OrderDateKey, CustomerKey, SalespersonPersonKey, ProductKey, Quantity, UnitPrice, Sales ) 
SELECT 
	dd.OrderDateKey, -- Fyra Nycklar från dimensioner
	dc.CustomerKey,
	dsp.SalespersonPersonKey,
	dp.ProductKey,
	il.Quantity,
	il.UnitPrice,
	il.Quantity * il.UnitPrice AS Sales --Här gör jag beräkningen som sparar på prestanda plus att man undviker en Calculated column
FROM WideWorldImporters.Sales.InvoiceLines il 
INNER JOIN WideWorldImporters.Sales.Invoices i ON il.InvoiceID = i.InvoiceID --  Sales.InvoiceLines innehåller både Quantity, UnitPrice och OrderID.
INNER JOIN WWI_DW.dbo.DimDate dd ON CAST(i.InvoiceDate AS DATE) = dd.Date 
INNER JOIN WWI_DW.dbo.DimCustomer dc ON i.CustomerID = dc.CustomerID 
INNER JOIN WWI_DW.dbo.DimSalesPerson dsp ON i.SalespersonPersonID = dsp.SalespersonPersonID 
INNER JOIN WWI_DW.dbo.DimProduct dp ON il.StockItemID = dp.SKUNumber

	WHERE NOT EXISTS (					--En sats för att inte få dubletter. Jag har valt "Where not exists" sats för den är bättre i stora databaser. 
		SELECT 1 FROM WWI_DW.dbo.FactSales fs 
		WHERE fs.OrderDateKey = dd.OrderDateKey AND
		fs.CustomerKey = dc.CustomerKey AND
		fs.SalespersonPersonKey = dsp.SalespersonPersonKey AND
		fs.ProductKey = dp.ProductKey AND
		fs.Quantity = il.Quantity AND
		fs.UnitPrice = il.UnitPrice AND
		fs.Sales = il.Quantity * il.UnitPrice ) 
			ORDER BY dd.OrderDateKey, dc.CustomerKey, dsp.SalespersonPersonKey; --Sorterar Efter Orderdatekey>Customerkey>Salespersonkey


/*Här skapar jag en stored procedure för skojs skull som visar försäljningen för varje månad.
Det verkade intressant då vi pratade om det på lektionen*/
CREATE PROCEDURE 
			FörsäljningPerMånad AS 
			BEGIN 
			SELECT 
			FORMAT(CAST(CONVERT(char(8), OrderDateKey) AS date), 'yyyy-MM') AS Månad,
			SUM(Sales) AS TotalFörsäljning
			FROM dbo.FactSales 
			GROUP BY FORMAT(CAST(CONVERT(char(8), OrderDateKey) AS date), 'yyyy-MM') 
			ORDER BY Månad; 
			END;
			GO
-- Visar försäljningen per Månad
EXEC dbo.FörsäljningPerMånad;