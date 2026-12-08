program test_nusvc_probability
 use sklearn_common,only:dp,require
 use sklearn_nu_classification,only:nu_svc
 use sklearn_sparse,only:csr_matrix,csr_from_dense
 use,intrinsic::ieee_arithmetic
 use,intrinsic::ieee_exceptions
 implicit none
 type(nu_svc)::model,sparse,precomputed
 type(csr_matrix)::wide
 real(dp)::x(9,2),w(9),query(4,2),small_wide(12,2)
 real(dp),allocatable::p(:,:),q(:,:),gram(:,:),query_gram(:,:),lp(:,:)
 real(dp),parameter::source_wide(12,3)=reshape([ &
  0.35895320209296039_dp, 0.36038098440248578_dp, 0.46332215590238973_dp, &
  0.42165348629675958_dp, 0.4509060967800268_dp, 0.44056370481935736_dp, &
  0.40367992677185544_dp, 0.43956126230630194_dp, 0.40885138274938182_dp, &
  0.42105636262600499_dp, 0.54226355589016628_dp, 0.36901108552608375_dp, &
  0.35784040190788768_dp, 0.32019479112776877_dp, 0.30220990082775834_dp, &
  0.31756988793890223_dp, 0.29958052228292253_dp, 0.32349736647645827_dp, &
  0.32968777570245833_dp, 0.31297464006725312_dp, 0.35617174597953005_dp, &
  0.31314402576534223_dp, 0.30676656736749575_dp, 0.39581997527381269_dp, &
  0.28320639599915204_dp, 0.31942422446974539_dp, 0.23446794326985201_dp, &
  0.26077662576433802_dp, 0.24951338093705069_dp, 0.2359389287041844_dp, &
  0.26663229752568607_dp, 0.24746409762644481_dp, 0.23497687127108816_dp, &
  0.26579961160865279_dp, 0.15096987674233803_dp, 0.23516893920010357_dp &
 ],[12,3])
 real(dp),parameter::source_dense(12,3)=reshape([ &
  0.35895320209296055_dp, 0.36038098440248612_dp, 0.46332215590239001_dp, &
  0.42165348629675997_dp, 0.45090609678002713_dp, 0.44056370481935769_dp, &
  0.40367992677258469_dp, 0.43956126230330406_dp, 0.40885138274938204_dp, &
  0.42105636262600521_dp, 0.54226355589016662_dp, 0.36901108552608392_dp, &
  0.35784040190788718_dp, 0.3201947911277685_dp, 0.30220990082775795_dp, &
  0.31756988793890201_dp, 0.29958052228292209_dp, 0.32349736647645794_dp, &
  0.32968777570168811_dp, 0.31297464007041259_dp, 0.35617174597952972_dp, &
  0.31314402576534189_dp, 0.3067665673674953_dp, 0.39581997527381246_dp, &
  0.28320639599915198_dp, 0.3194242244697455_dp, 0.23446794326985199_dp, &
  0.26077662576433813_dp, 0.24951338093705072_dp, 0.23593892870418443_dp, &
  0.26663229752572687_dp, 0.24746409762628319_dp, 0.23497687127108813_dp, &
  0.26579961160865279_dp, 0.15096987674233794_dp, 0.23516893920010354_dp &
 ],[12,3])
 integer::y(9),i
 integer,allocatable::r0(:),r1(:)
 logical::f0(size(ieee_all)),f1(size(ieee_all)),h0(size(ieee_all)),h1(size(ieee_all))
 type(ieee_status_type)::status
 character(32)::mode
 call get_command_argument(1,mode)
 x(:,1)=[-2._dp,-1.5_dp,-1._dp,0._dp,.2_dp,.5_dp,1._dp,1.5_dp,2._dp];x(:,2)=[(real(mod(i,3),dp),i=1,9)]
 y=[2,2,2,5,5,5,9,9,9];query=x([1,4,7,9],:);w=[1._dp,2._dp,1._dp,0._dp,1._dp,2._dp,1._dp,1._dp,1._dp]
 select case(trim(mode))
 case('unfitted');model%probability=.true.;p=model%predict_proba(query)
 case('disabled');call model%fit(x,y);p=model%predict_proba(query)
 case('toggled');call model%fit(x,y);model%probability=.true.;p=model%predict_proba(query)
 case('seed');model%random_state=-1;call model%fit(x,y)
 end select
 model%probability=.true.;model%random_state=17;model%kernel='linear';model%tol=1.e-7_dp;model%nu=.35_dp
 call random_seed(size=i);allocate(r0(i),r1(i));call random_seed(get=r0)
 call ieee_get_status(status);call ieee_set_flag(ieee_all,.false.);call ieee_set_flag(ieee_underflow,.true.)
 call ieee_get_flag(ieee_all,f0);call ieee_get_halting_mode(ieee_all,h0)
 call model%fit(x,y,w);p=model%predict_proba(query);lp=model%predict_log_proba(query)
 call ieee_get_flag(ieee_all,f1);call ieee_get_halting_mode(ieee_all,h1)
 call require(all(f0.eqv.f1).and.all(h0.eqv.h1),'NuSVC calibration preserves full IEEE state');call ieee_set_status(status)
 call require(all(ieee_is_finite(p)).and.all(p>0).and.all(p<1),'NuSVC finite positive calibrated probabilities')
 call require(maxval(abs(sum(p,dim=2)-1))<1.e-12_dp,'NuSVC probabilities normalized')
 call require(maxval(abs(exp(lp)-p))<1.e-14_dp,'NuSVC log probabilities')
 call require(size(model%probA_)==3.and.size(model%probB_)==3,'NuSVC pair calibration fields')
 sparse=model;call sparse%fit(csr_from_dense(x),y,w);q=sparse%predict_proba(csr_from_dense(query))
 call require(maxval(abs(p-q))<1.e-7_dp,'NuSVC dense CSR calibration consistency')
 precomputed=model;precomputed%kernel='precomputed';gram=matmul(x,transpose(x));query_gram=matmul(query,transpose(x))
 call precomputed%fit(gram,y,w);q=precomputed%predict_proba(query_gram)
 call require(all(ieee_is_finite(q)).and.maxval(abs(sum(q,dim=2)-1))<1.e-12_dp,'NuSVC precomputed probabilities')
 call require(maxval(abs(model%probA_-precomputed%probA_))<1.e-12_dp.and. &
 maxval(abs(model%probB_-precomputed%probB_))<1.e-12_dp,'NuSVC precomputed calibration parameters')
 sparse=nu_svc();sparse%probability=.true.;sparse%nu=.8_dp;sparse%random_state=0
 call ieee_get_status(status);call ieee_get_flag(ieee_all,f0);call ieee_get_halting_mode(ieee_all,h0)
 call sparse%fit(x(:7,:),[2,5,2,5,2,5,2]);q=sparse%predict_proba(query)
 call ieee_get_flag(ieee_all,f1);call ieee_get_halting_mode(ieee_all,h1)
 call require(all(f0.eqv.f1).and.all(h0.eqv.h1),'NuSVC high-nu probability folds preserve IEEE state');call ieee_set_status(status)
 call random_seed(get=r1);call require(all(r0==r1),'NuSVC calibration preserves intrinsic RNG')
 model%probability=.false.
 call model%fit(x,y);call require(size(model%probA_)==0.and.size(model%probB_)==0,'NuSVC nonprobability refit clears calibration')
 wide%n_rows=12;wide%n_cols=50000000
 wide%indptr=[(i,i=1,13)];wide%indices=[(1+mod(i,2)*49999999,i=1,12)];wide%data=[(real(i,dp)/12,i=1,12)]
 model=nu_svc();model%probability=.true.;model%gamma=.4_dp;model%tol=1.e-6_dp;model%nu=.35_dp
 call model%fit(wide,[2,5,9,2,5,9,2,5,9,2,5,9]);p=model%predict_proba(wide)
 call require(all(ieee_is_finite(p)).and.maxval(abs(sum(p,dim=2)-1))<1.e-12_dp,'wide CSR calibration without dense features')
 small_wide=0
 do i=1,12
  small_wide(i,1+mod(i,2))=wide%data(i)
 end do
 sparse=model;call sparse%fit(small_wide,[2,5,9,2,5,9,2,5,9,2,5,9]);q=sparse%predict_proba(small_wide)
 ! sklearn itself differs between these storage routes by more than 1e-12.
 ! Frozen Source witness: validation/fixtures/nusvc_wide_compact_rounding.json.
 call require(maxval(abs(p-source_wide))<1.e-11_dp,'wide CSR probability matches sklearn CSR')
 call require(maxval(abs(q-source_dense))<1.e-11_dp,'compact dense probability matches sklearn dense')
 call sparse%fit(csr_from_dense(small_wide),[2,5,9,2,5,9,2,5,9,2,5,9]);q=sparse%predict_proba(csr_from_dense(small_wide))
 call require(maxval(abs(p-q))<1.e-12_dp,'wide sparse probability equals compact CSR representation')
 print *,'NuSVC probability calibration: dense, CSR, precomputed, refit, IEEE and RNG: PASS'
end program
