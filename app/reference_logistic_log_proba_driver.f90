program reference_logistic_log_proba_driver
 use sklearn_common,only:dp
 use sklearn_linear_model,only:logistic_regression,logistic_regression_cv
 use sklearn_frozen,only:frozen_estimator
 use sklearn_sparse,only:csr_from_dense
 implicit none
 class(logistic_regression),allocatable,target::model
 type(frozen_estimator)::frozen
 real(dp),allocatable::query(:,:),a(:,:),b(:,:),c(:,:)
 integer::which,k,p,n,mode,liblinear,rows,i,unit
 character(1024)::path
 call get_command_argument(1,path);open(newunit=unit,file=trim(path),status='old')
 read(unit,*)which,k,p,n,mode,liblinear
 if(which==0)then
  allocate(logistic_regression::model)
 else
  allocate(logistic_regression_cv::model)
 end if
 model%classes_=[-5,3,17,25,80];model%classes_=model%classes_(:k)
 rows=k;if(k==2)rows=1
 allocate(model%coef_(rows,p),model%intercept_(rows),query(n,p))
 do i=1,rows
  read(unit,*)model%coef_(i,:)
 end do
 read(unit,*)model%intercept_
 do i=1,n
  read(unit,*)query(i,:)
 end do
 close(unit)
 model%multi_class='auto'
 if(mode==1)model%multi_class='ovr'
 if(mode==2)model%multi_class='multinomial'
 if(liblinear==1)model%solver='liblinear'
 a=model%predict_log_proba(query);b=model%predict_log_proba(csr_from_dense(query))
 frozen%estimator=>model;c=frozen%predict_log_proba(query)
 write(*,'(*(es26.17e3,1x))')a,b,c
end program
