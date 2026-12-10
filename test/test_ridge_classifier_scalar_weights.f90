program test_ridge_classifier_scalar_weights
 use sklearn_common,only:dp,require
 use sklearn_ridge_classification,only:ridge_classifier,ridge_classifier_cv
 use sklearn_sparse,only:csr_matrix,csr_from_dense
 use sklearn_csc,only:csc_matrix,csc_from_csr
 implicit none
 type(ridge_classifier)::a,b
 type(ridge_classifier_cv)::c,d
 type(csr_matrix)::csr
 type(csc_matrix)::csc
 real(dp)::x(18,3),w(18)
 real(dp),allocatable::wide(:,:)
 integer::y(18),ym(18,2),i
 do i=1,18
  x(i,:)=[sin(real(i,dp)),cos(real(i,dp)),real(i,dp)/18]
  y(i)=mod(i,2);ym(i,:)=[mod(i,2),mod(i,3)/2]
 enddo
 w=2;csr=csr_from_dense(x);csc=csc_from_csr(csr)
 call a%fit(x,y,2._dp);call b%fit(x,y,w);call same_base()
 call a%fit(x,ym,2._dp);call b%fit(x,ym,w);call same_base()
 call a%fit(csr,y,2._dp);call b%fit(csr,y,w);call same_base()
 call a%fit(csr,ym,2._dp);call b%fit(csr,ym,w);call same_base()
 call a%fit(csc,y,2._dp);call b%fit(csc,y,w);call same_base()
 call a%fit(csc,ym,2._dp);call b%fit(csc,ym,w);call same_base()
 call c%fit(x,y,2._dp);call d%fit(x,y,w);call same_cv()
 call c%fit(x,ym,2._dp);call d%fit(x,ym,w);call same_cv()
 call c%fit(csr,y,2._dp);call d%fit(csr,y,w);call same_cv()
 call c%fit(csr,ym,2._dp);call d%fit(csr,ym,w);call same_cv()
 call c%fit(csc,y,2._dp);call d%fit(csc,y,w);call same_cv()
 call c%fit(csc,ym,2._dp);call d%fit(csc,ym,w);call same_cv()
 allocate(wide(8,100000));wide=0
 do i=1,8
  wide(i,i)=1
 enddo
 a=ridge_classifier();call a%fit(wide,[(mod(i,2),i=1,8)])
 call require(a%solver_=='cholesky'.and.a%score(wide,[(mod(i,2),i=1,8)])==1,'wide dense auto fit uses the dual solve')
 call require(maxval(abs(a%coef_(1,:8)-[(merge(1._dp,-1._dp,mod(i,2)==1),i=1,8)]/2))<1.e-10_dp.and. &
   all(a%coef_(1,9:)==0),'independent wide ridge coefficient identity')
 print *,'All twelve base/CV dense/CSR/CSC scalar-weight routes agree with vector weights'
contains
 subroutine same_base()
  call require(all(a%coef_==b%coef_).and.all(a%intercept_==b%intercept_),'base scalar weight forwarding')
 end subroutine
 subroutine same_cv()
  call require(allocated(c%cv_scores_).and.allocated(d%cv_scores_),'scalar binding dispatches to CV override')
  call require(c%alpha_==d%alpha_.and.all(c%coef_==d%coef_),'CV scalar weight forwarding')
 end subroutine
end program
